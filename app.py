import argparse
import cv2
import numpy as np
import onnxruntime as ort


# YOLOv8-face landmark indices (5 facial keypoints)
# Each keypoint: (x, y, visibility) → 5 * 3 = 15 values
# Output layout per anchor: [cx, cy, w, h, conf, kp0_x, kp0_y, kp0_v, ..., kp4_x, kp4_y, kp4_v]
KP_COLORS = [
    (0, 255, 0),    # left eye
    (255, 0, 0),    # right eye
    (0, 0, 255),    # nose
    (255, 255, 0),  # left mouth corner
    (0, 255, 255),  # right mouth corner
]


def preprocess(image: np.ndarray, input_size: int = 640):
    """Resize and normalise the image to the model input format.

    Returns:
        blob:  float32 array of shape (1, 3, input_size, input_size)
        scale: uniform scale factor (same for both axes) used to map
               coordinates back to the original image space
        pad_x: horizontal letterbox padding (pixels on each side)
        pad_y: vertical letterbox padding (pixels on each side)
    """
    h, w = image.shape[:2]

    # Letterbox resize – keep aspect ratio, pad the rest with grey
    scale = min(input_size / w, input_size / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_x = (input_size - new_w) // 2
    pad_y = (input_size - new_h) // 2
    padded = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
    padded[pad_y: pad_y + new_h, pad_x: pad_x + new_w] = resized

    # HWC BGR → CHW RGB, normalise to [0, 1]
    blob = padded[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    blob = np.expand_dims(blob, axis=0)

    return blob, scale, pad_x, pad_y


def postprocess(outputs: np.ndarray, scale: float, pad_x: int, pad_y: int,
                conf_thresh: float = 0.25, iou_thresh: float = 0.45):
    """Decode the raw model output into detections.

    Args:
        outputs: raw output of shape (1, 20, 8400)
        scale:   single scale factor applied during preprocessing
        pad_x:   horizontal letterbox padding (pixels)
        pad_y:   vertical letterbox padding (pixels)
        conf_thresh: confidence threshold for filtering detections
        iou_thresh:  IoU threshold for NMS

    Returns:
        List of dicts with keys: 'box' (x1,y1,x2,y2), 'conf', 'keypoints'
    """
    # outputs shape: (1, 20, 8400) → transpose to (8400, 20)
    preds = outputs[0].T  # (8400, 20)

    boxes_xywh = preds[:, :4]   # cx, cy, w, h (in letterboxed-image pixels)
    confs = preds[:, 4]          # objectness/confidence
    keypoints = preds[:, 5:]     # (8400, 15) → 5 kps × (x, y, vis)

    # Filter by confidence
    mask = confs > conf_thresh
    boxes_xywh = boxes_xywh[mask]
    confs = confs[mask]
    keypoints = keypoints[mask]

    if len(boxes_xywh) == 0:
        return []

    # Convert cx,cy,w,h → x1,y1,x2,y2
    x1 = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2
    y1 = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2
    x2 = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2
    y2 = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2
    boxes = np.stack([x1, y1, x2, y2], axis=1)

    # NMS (OpenCV expects [x, y, w, h] and float lists)
    cv_boxes = [[float(b[0]), float(b[1]),
                 float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes]
    indices = cv2.dnn.NMSBoxes(cv_boxes, confs.tolist(), conf_thresh, iou_thresh)

    detections = []
    for i in indices:
        idx = int(i)
        bx1 = (float(boxes[idx, 0]) - pad_x) / scale
        by1 = (float(boxes[idx, 1]) - pad_y) / scale
        bx2 = (float(boxes[idx, 2]) - pad_x) / scale
        by2 = (float(boxes[idx, 3]) - pad_y) / scale

        kps = []
        for k in range(5):
            kx = (float(keypoints[idx, k * 3]) - pad_x) / scale
            ky = (float(keypoints[idx, k * 3 + 1]) - pad_y) / scale
            kv = float(keypoints[idx, k * 3 + 2])
            kps.append((kx, ky, kv))

        detections.append({
            "box": (bx1, by1, bx2, by2),
            "conf": float(confs[idx]),
            "keypoints": kps,
        })

    return detections


def draw_detections(image: np.ndarray, detections: list) -> np.ndarray:
    """Draw bounding boxes and facial landmarks onto a copy of *image*.

    The original image is not modified; a new annotated image is returned.
    """
    result = image.copy()

    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["box"]]
        conf = det["conf"]

        # Bounding box
        cv2.rectangle(result, (x1, y1), (x2, y2), color=(0, 255, 0), thickness=2)

        # Confidence label
        label = f"{conf:.2f}"
        (lw, lh), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(result, (x1, y1 - lh - baseline - 4), (x1 + lw, y1), (0, 255, 0), -1)
        cv2.putText(result, label, (x1, y1 - baseline - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

        # Facial keypoints
        for idx, (kx, ky, kv) in enumerate(det["keypoints"]):
            color = KP_COLORS[idx % len(KP_COLORS)]
            cv2.circle(result, (int(round(kx)), int(round(ky))), 3, color, -1)

    return result


def run(model_path: str, image_path: str, output_path: str = "output_result.jpg",
        conf_thresh: float = 0.25, iou_thresh: float = 0.45) -> None:
    """Run YOLOv8-face inference on *image_path* and save the annotated result."""
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    # Preprocess
    blob, scale, pad_x, pad_y = preprocess(image)

    # Load ONNX model and run inference
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name   # "images"
    outputs = session.run(None, {input_name: blob})
    raw_output = outputs[0]  # (1, 20, 8400)

    # Post-process
    detections = postprocess(raw_output, scale, pad_x, pad_y, conf_thresh, iou_thresh)

    print(f"Detected {len(detections)} face(s).")

    # Draw and save
    result_image = draw_detections(image, detections)
    cv2.imwrite(output_path, result_image)
    print(f"Result saved to: {output_path}")

def output_path(arg:argparse.Namespace) -> str:
    '''
    rename the output filename with {input_image_path}/{basename}_result.jpg if the output filename is not specified
    the output path is the same with the input image path, but with the suffix "_result.jpg"
    
    '''
    if arg.output == "output_result.jpg":
        import os
        dirname = os.path.dirname(arg.image)
        basename = os.path.basename(arg.image).split('.')[0]
        arg.output = os.path.join(dirname, f"{basename}_result.jpg")


    return arg.output


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv8-face ONNX inference")
    parser.add_argument("--model", required=True, help="Path to the ONNX model file")
    parser.add_argument("--image", required=True, help="Path to the input image")
    parser.add_argument("--output", default="output_result.jpg",
                        help="Output image path (default: output_result.jpg)")
    parser.add_argument("--conf-thresh", type=float, default=0.25,
                        help="Confidence threshold (default: 0.25)")
    parser.add_argument("--iou-thresh", type=float, default=0.45,
                        help="IoU threshold for NMS (default: 0.45)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        model_path=args.model,
        image_path=args.image,
        output_path=output_path(args),
        conf_thresh=args.conf_thresh,
        iou_thresh=args.iou_thresh,
    )
