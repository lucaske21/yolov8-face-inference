# yolov8-face-inference

An inference script that detects faces in an image using a **YOLOv8-face** ONNX model, draws bounding boxes and facial landmarks, and saves the annotated result as `output_result.jpg`.

## Model details

| Property    | Value                              |
|-------------|------------------------------------|
| Format      | ONNX                               |
| Type        | yolov8n-face (trained on WiderFace)|
| Input name  | `images`                           |
| Input shape | `float32[1, 3, 640, 640]`          |
| Output name | `output0`                          |
| Output shape| `float32[1, 20, 8400]`             |

The 20 values per anchor are: `[cx, cy, w, h, conf, kp0_x, kp0_y, kp0_v, …, kp4_x, kp4_y, kp4_v]`
(4 bbox + 1 confidence + 5 facial keypoints × 3).

## Installation

```bash
uv venv --python 3.10
pip install -r requirements.txt
```

## Usage

```bash
python app.py --model yolov8n-face.onnx --image input.jpg
```

### Options

| Argument        | Default              | Description                         |
|-----------------|----------------------|-------------------------------------|
| `--model`       | *(required)*         | Path to the ONNX model file         |
| `--image`       | *(required)*         | Path to the input image             |
| `--output`      | `output_result.jpg`  | Path for the annotated output image |
| `--conf-thresh` | `0.25`               | Confidence score threshold          |
| `--iou-thresh`  | `0.45`               | IoU threshold for NMS               |

## Output

The script prints the number of detected faces and saves the annotated image at the path specified by `--output` (default: `output_result.jpg`).

Annotations:
- **Green rectangles** – face bounding boxes with confidence score
- **Coloured dots** – 5 facial landmarks (left eye, right eye, nose, left/right mouth corners)
