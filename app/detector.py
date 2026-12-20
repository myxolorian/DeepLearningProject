"""
detector.py — Clean Model A (RT-DETR) Detection Helper.

Contains only 3 simple functions so the entire flow is easy to read:
  1. load_model()             -> Loads your trained RT-DETR model (Models/best.pt)
  2. parse_prediction()       -> Extracts boxes and fall confidence from 1 RT-DETR result
  3. draw_boxes_and_banner()  -> Draws Green (nofall) / Red (fall) boxes + top status bar
"""

from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import RTDETR

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "Models" / "best.pt"


def load_model() -> tuple[RTDETR, str]:
    """Load the frozen RT-DETR model once and detect whether CUDA GPU is active."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = RTDETR(str(MODEL_PATH))
    return model, device


def parse_prediction(result) -> tuple[float, list[dict]]:
    """
    Read 1 RT-DETR prediction result and return:
      - fall_conf : highest confidence score for class 'fall' (0.0 if no fall detected)
      - boxes     : list of boxes to draw (coords, text label, BGR color)
    """
    fall_scores = []
    boxes_to_draw = []

    for box in result.boxes:
        coords = [int(v) for v in box.xyxy[0].cpu().numpy().tolist()]
        class_id = int(box.cls[0])
        conf = float(box.conf[0])

        if class_id == 1:  # Class 1 = fall
            fall_scores.append(conf)
            boxes_to_draw.append({
                "coords": coords,
                "label": f"fall {conf:.2f}",
                "color": (0, 0, 255),      # Red
            })
        else:              # Class 0 = nofall
            boxes_to_draw.append({
                "coords": coords,
                "label": f"nofall {conf:.2f}",
                "color": (0, 200, 0),      # Green
            })

    fall_conf = max(fall_scores) if len(fall_scores) > 0 else 0.0
    return fall_conf, boxes_to_draw


def draw_boxes_and_banner(
    frame_bgr: np.ndarray,
    boxes: list[dict],
    banner_text: str,
    is_fall: bool,
) -> np.ndarray:
    """Draw bounding boxes + top status banner and convert BGR -> RGB for Streamlit."""
    canvas = frame_bgr.copy()
    height, width = canvas.shape[:2]

    # 1. Draw each detected bounding box
    for item in boxes:
        x1, y1, x2, y2 = item["coords"]
        color = item["color"]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            canvas,
            item["label"],
            (x1, max(55, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
        )

    # 2. Draw top status bar
    bar_color = (0, 0, 180) if is_fall else (25, 25, 25)
    text_color = (255, 255, 255) if is_fall else (0, 230, 120)
    cv2.rectangle(canvas, (0, 0), (width, 42), bar_color, -1)
    cv2.putText(canvas, banner_text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, text_color, 2)

    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
