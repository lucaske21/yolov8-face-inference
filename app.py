import argparse
import cv2
import numpy as np
import onnxruntime as ort
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass


@dataclass
class Detection:
    """Data class to store detection results."""
    box: Tuple[float, float, float, float]  # (x1, y1, x2, y2)
    confidence: float
    keypoints: List[Tuple[float, float, float]]  # [(x, y, visibility), ...]


class Preprocessor:
    """Handles image preprocessing for YOLOv8-face model."""
    
    def __init__(self, input_size: int = 640):
        self.input_size = input_size
        self.pad_color = 114  # Grey padding
    
    def process(self, image: np.ndarray) -> Tuple[np.ndarray, float, int, int]:
        """Preprocess image for model input.
        
        Args:
            image: Input BGR image
            
        Returns:
            Tuple of (blob, scale, pad_x, pad_y)
        """
        h, w = image.shape[:2]
        
        # Calculate letterbox resize parameters
        scale = min(self.input_size / w, self.input_size / h)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        
        # Resize image
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # Add padding
        pad_x = (self.input_size - new_w) // 2
        pad_y = (self.input_size - new_h) // 2
        padded = np.full((self.input_size, self.input_size, 3), self.pad_color, dtype=np.uint8)
        padded[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
        
        # Convert to model input format (BGR → RGB, HWC → CHW, normalize)
        blob = padded[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        blob = np.expand_dims(blob, axis=0)
        
        return blob, scale, pad_x, pad_y


class Postprocessor:
    """Handles postprocessing of YOLOv8-face model outputs."""
    
    # Keypoint colors for visualization
    KP_COLORS = [
        (0, 255, 0),    # left eye
        (255, 0, 0),    # right eye
        (0, 0, 255),    # nose
        (255, 255, 0),  # left mouth corner
        (0, 255, 255),  # right mouth corner
    ]
    
    def __init__(self, conf_thresh: float = 0.25, iou_thresh: float = 0.45):
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
    
    def process(self, outputs: np.ndarray, scale: float, 
                pad_x: int, pad_y: int) -> List[Detection]:
        """Decode model output into detections.
        
        Args:
            outputs: Raw model output of shape (1, 20, 8400)
            scale: Scale factor from preprocessing
            pad_x: Horizontal padding from preprocessing
            pad_y: Vertical padding from preprocessing
            
        Returns:
            List of Detection objects
        """
        # Transpose to (8400, 20) for easier processing
        preds = outputs[0].T
        
        boxes_xywh = preds[:, :4]   # cx, cy, w, h
        confs = preds[:, 4]         # confidence scores
        keypoints = preds[:, 5:]    # keypoints data
        
        # Filter by confidence threshold
        mask = confs > self.conf_thresh
        boxes_xywh = boxes_xywh[mask]
        confs = confs[mask]
        keypoints = keypoints[mask]
        
        if len(boxes_xywh) == 0:
            return []
        
        # Convert cx,cy,w,h to x1,y1,x2,y2
        boxes = self._convert_to_corners(boxes_xywh)
        
        # Apply NMS
        indices = self._apply_nms(boxes, confs)
        
        # Convert back to original image coordinates and create detections
        return self._create_detections(boxes, confs, keypoints, indices, scale, pad_x, pad_y)
    
    def _convert_to_corners(self, boxes_xywh: np.ndarray) -> np.ndarray:
        """Convert center format to corner format."""
        x1 = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2
        y1 = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2
        x2 = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2
        y2 = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2
        return np.stack([x1, y1, x2, y2], axis=1)
    
    def _apply_nms(self, boxes: np.ndarray, confs: np.ndarray) -> List[int]:
        """Apply Non-Maximum Suppression."""
        cv_boxes = [[float(b[0]), float(b[1]), 
                     float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes]
        indices = cv2.dnn.NMSBoxes(cv_boxes, confs.tolist(), 
                                   self.conf_thresh, self.iou_thresh)
        return [int(i) for i in indices]
    
    def _create_detections(self, boxes: np.ndarray, confs: np.ndarray,
                          keypoints: np.ndarray, indices: List[int],
                          scale: float, pad_x: int, pad_y: int) -> List[Detection]:
        """Create Detection objects from processed data."""
        detections = []
        
        for idx in indices:
            # Transform box coordinates back to original image space
            bx1 = (float(boxes[idx, 0]) - pad_x) / scale
            by1 = (float(boxes[idx, 1]) - pad_y) / scale
            bx2 = (float(boxes[idx, 2]) - pad_x) / scale
            by2 = (float(boxes[idx, 3]) - pad_y) / scale
            
            # Transform keypoint coordinates
            kps = []
            for k in range(5):
                kx = (float(keypoints[idx, k * 3]) - pad_x) / scale
                ky = (float(keypoints[idx, k * 3 + 1]) - pad_y) / scale
                kv = float(keypoints[idx, k * 3 + 2])
                kps.append((kx, ky, kv))
            
            detection = Detection(
                box=(bx1, by1, bx2, by2),
                confidence=float(confs[idx]),
                keypoints=kps
            )
            detections.append(detection)
        
        return detections


class Visualizer:
    """Handles visualization of detection results."""
    
    def __init__(self, keypoint_colors: Optional[List[Tuple[int, int, int]]] = None):
        self.keypoint_colors = keypoint_colors or Postprocessor.KP_COLORS
    
    def draw_detections(self, image: np.ndarray, detections: List[Detection]) -> np.ndarray:
        """Draw bounding boxes and keypoints on image.
        
        Args:
            image: Original image
            detections: List of Detection objects
            
        Returns:
            Annotated image
        """
        result = image.copy()
        
        for det in detections:
            self._draw_detection(result, det)
        
        return result
    
    def _draw_detection(self, image: np.ndarray, detection: Detection) -> None:
        """Draw a single detection on the image."""
        # Draw bounding box
        x1, y1, x2, y2 = [int(round(v)) for v in detection.box]
        cv2.rectangle(image, (x1, y1), (x2, y2), color=(0, 255, 0), thickness=2)
        
        # Draw confidence label
        self._draw_confidence_label(image, (x1, y1), detection.confidence)
        
        # Draw keypoints
        self._draw_keypoints(image, detection.keypoints)
    
    def _draw_confidence_label(self, image: np.ndarray, position: Tuple[int, int], 
                               confidence: float) -> None:
        """Draw confidence score label."""
        label = f"{confidence:.2f}"
        x, y = position
        (lw, lh), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        
        # Draw background
        cv2.rectangle(image, (x, y - lh - baseline - 4), (x + lw, y), (0, 255, 0), -1)
        
        # Draw text
        cv2.putText(image, label, (x, y - baseline - 2),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    
    def _draw_keypoints(self, image: np.ndarray, keypoints: List[Tuple[float, float, float]]) -> None:
        """Draw facial keypoints."""
        for idx, (kx, ky, kv) in enumerate(keypoints):
            color = self.keypoint_colors[idx % len(self.keypoint_colors)]
            cv2.circle(image, (int(round(kx)), int(round(ky))), 3, color, -1)


class ModelInference:
    """Handles ONNX model inference."""
    
    def __init__(self, model_path: str, providers: List[str] = None):
        """
        Args:
            model_path: Path to the ONNX model file
            providers: Execution providers (default: CPU)
        """
        self.model_path = model_path
        self.providers = providers or ["CPUExecutionProvider"]
        self.session = None
        self.input_name = None
    
    def load_model(self) -> None:
        """Load the ONNX model."""
        try:
            self.session = ort.InferenceSession(self.model_path, providers=self.providers)
            self.input_name = self.session.get_inputs()[0].name
        except Exception as e:
            raise RuntimeError(f"Failed to load model from {self.model_path}: {e}")
    
    def inference(self, input_tensor: np.ndarray) -> np.ndarray:
        """Run inference on the input tensor.
        
        Args:
            input_tensor: Preprocessed input tensor
            
        Returns:
            Model output tensor
        """
        if self.session is None:
            self.load_model()
        
        outputs = self.session.run(None, {self.input_name: input_tensor})
        return outputs[0]


class YOLOv8FaceDetector:
    """Main class that orchestrates the face detection pipeline."""
    
    def __init__(self, model_path: str, conf_thresh: float = 0.25, 
                 iou_thresh: float = 0.45, input_size: int = 640):
        """
        Args:
            model_path: Path to the ONNX model file
            conf_thresh: Confidence threshold for detections
            iou_thresh: IoU threshold for NMS
            input_size: Input size for the model
        """
        self.preprocessor = Preprocessor(input_size=input_size)
        self.postprocessor = Postprocessor(conf_thresh=conf_thresh, iou_thresh=iou_thresh)
        self.visualizer = Visualizer()
        self.model = ModelInference(model_path)
        
    def detect(self, image: np.ndarray) -> List[Detection]:
        """Detect faces in the image.
        
        Args:
            image: Input BGR image
            
        Returns:
            List of Detection objects
        """
        # Preprocess
        blob, scale, pad_x, pad_y = self.preprocessor.process(image)
        
        # Inference
        raw_output = self.model.inference(blob)
        
        # Postprocess
        detections = self.postprocessor.process(raw_output, scale, pad_x, pad_y)
        
        return detections
    
    def detect_and_draw(self, image: np.ndarray) -> np.ndarray:
        """Detect faces and draw results.
        
        Args:
            image: Input BGR image
            
        Returns:
            Annotated image with detections
        """
        detections = self.detect(image)
        return self.visualizer.draw_detections(image, detections)


class ImageProcessor:
    """Handles image loading and saving operations."""
    
    @staticmethod
    def load_image(image_path: str) -> np.ndarray:
        """Load image from file.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Loaded image as numpy array
            
        Raises:
            FileNotFoundError: If image cannot be loaded
        """
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        return image
    
    @staticmethod
    def save_image(image: np.ndarray, output_path: str) -> None:
        """Save image to file.
        
        Args:
            image: Image to save
            output_path: Path where to save the image
        """
        cv2.imwrite(output_path, image)
    
    @staticmethod
    def get_output_path(input_path: str, output_path: Optional[str] = None,
                       suffix: str = "_result") -> str:
        """Generate output path based on input path.
        
        Args:
            input_path: Path to the input image
            output_path: Desired output path (if None, generates from input)
            suffix: Suffix to append to filename if generating output path
            
        Returns:
            Output path string
        """
        if output_path:
            return output_path
        
        # Generate output path from input path
        input_path = Path(input_path)
        output_filename = f"{input_path.stem}{suffix}{input_path.suffix}"
        return str(input_path.parent / output_filename)


class CLI:
    """Command-line interface for the face detector."""
    
    def __init__(self):
        self.parser = self._create_parser()
    
    def _create_parser(self) -> argparse.ArgumentParser:
        """Create argument parser."""
        parser = argparse.ArgumentParser(description="YOLOv8-face ONNX inference")
        parser.add_argument("--model", required=True, 
                           help="Path to the ONNX model file")
        parser.add_argument("--image", required=True, 
                           help="Path to the input image")
        parser.add_argument("--output", default=None,
                           help="Output image path (default: derived from input path)")
        parser.add_argument("--conf-thresh", type=float, default=0.25,
                           help="Confidence threshold (default: 0.25)")
        parser.add_argument("--iou-thresh", type=float, default=0.45,
                           help="IoU threshold for NMS (default: 0.45)")
        return parser
    
    def parse_args(self) -> argparse.Namespace:
        """Parse command-line arguments."""
        return self.parser.parse_args()


class FaceDetectionApp:
    """Main application class."""
    
    def __init__(self):
        self.cli = CLI()
    
    def run(self, args: Optional[argparse.Namespace] = None) -> None:
        """Run the face detection application.
        
        Args:
            args: Command-line arguments (if None, parsed from sys.argv)
        """
        if args is None:
            args = self.cli.parse_args()
        
        # Setup paths
        output_path = ImageProcessor.get_output_path(args.image, args.output)
        
        print(f"Loading model from {args.model}...")
        
        # Initialize detector
        detector = YOLOv8FaceDetector(
            model_path=args.model,
            conf_thresh=args.conf_thresh,
            iou_thresh=args.iou_thresh
        )
        
        # Load image
        print(f"Loading image from {args.image}...")
        image = ImageProcessor.load_image(args.image)
        
        # Detect faces
        print("Running inference...")
        detections = detector.detect(image)
        print(f"Detected {len(detections)} face(s).")
        
        # Draw and save results
        result_image = detector.visualizer.draw_detections(image, detections)
        ImageProcessor.save_image(result_image, output_path)
        print(f"Result saved to: {output_path}")


def main():
    """Entry point for the application."""
    app = FaceDetectionApp()
    app.run()


if __name__ == "__main__":
    main()