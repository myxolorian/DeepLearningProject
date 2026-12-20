"""
detector.py — AI Detection Helper for the Elderly Fall Detection App.

This file keeps all Deep Learning math in clear, step-by-step functions so
streamlit_app.py stays super easy to read:
  1. load_models()          -> Loads Model A (RT-DETR) and Model B (Pose + 1D-CNN)
  2. detect_single_image()  -> Used by Flow 1 (Image Upload)
  3. extract_pose_step()    -> Extracts 17 skeleton dots + 56 static features (1 frame)
  4. predict_model_b()      -> Runs Temporal 1D-CNN on the last 20 frames (2.0 seconds)
  5. run_model_a()          -> Runs RT-DETR and filters out non-human pillow/object boxes
  6. combine_late_fusion()  -> Blends p_A and p_B using p_final = w * p_A + (1 - w) * p_B
"""

import json
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
from ultralytics import RTDETR, YOLO


# ==============================================================================
# 1. PATHS & CONSTANTS
# ==============================================================================
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_A_PATH = PROJECT_DIR / "Models" / "best.pt"
MODEL_B_PATH = PROJECT_DIR / "Models" / "pose_cnn1d_best.pt"
CONFIG_PATH = PROJECT_DIR / "Models" / "pose_fusion_config.json"

POSE_WEIGHTS_PATH = PROJECT_DIR / "Models" / "yolov8n-pose.pt"

WINDOW_LENGTH = 20     # 20 frames at 10 FPS = 2.0 seconds of motion
NUM_FEATURES = 91      # 56 static pose numbers + 35 motion speed numbers

# Pairs of COCO joint indices to connect when drawing a live human skeleton
SKELETON_CONNECTIONS = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),         # shoulders & arms
    (5, 11), (6, 12), (11, 12),                      # torso
    (11, 13), (13, 15), (12, 14), (14, 16),          # legs
]


# ==============================================================================
# 2. MODEL B ARCHITECTURE (Must match what we trained in Colab)
# ==============================================================================
class Temporal1DCNN(nn.Module):
    """Lightweight 1D-CNN that reads 20 frames of skeleton motion."""

    def __init__(self, in_features: int = NUM_FEATURES):
        super().__init__()
        self.net = nn.Sequential(
            # Block 1
            nn.Conv1d(in_features, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            # Block 2
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            # Block 3
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            # Average across the 20 time steps -> 128 summary numbers
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input shape: (Batch, Time=20, Features=91)
        # Conv1d expects: (Batch, Features=91, Time=20)
        x = x.transpose(1, 2)
        summary = self.net(x).squeeze(-1)
        logits = self.head(summary).squeeze(-1)
        return logits


def load_models() -> dict:
    """Load Model A, YOLOv8n-pose, Model B, and saved config once."""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load Model A (RT-DETR)
    model_a = RTDETR(str(MODEL_A_PATH))

    # Load frozen human skeleton extractor (YOLOv8n-pose)
    pose_extractor = YOLO(str(POSE_WEIGHTS_PATH))

    # Load Model B (Temporal 1D-CNN) if weights exist
    model_b = None
    if MODEL_B_PATH.exists():
        model_b = Temporal1DCNN(NUM_FEATURES).to(device)
        state_dict = torch.load(MODEL_B_PATH, map_location=device)
        model_b.load_state_dict(state_dict)
        model_b.eval()

    # Load fusion config
    config = {"fusion_w": 0.45, "fusion_threshold": 0.50}
    if CONFIG_PATH.exists():
        saved_cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        config.update(saved_cfg)

    return {
        "device": device,
        "model_a": model_a,
        "pose_extractor": pose_extractor,
        "model_b": model_b,
        "config": config,
    }


# ==============================================================================
# 3. HELPER: HUMAN-BOX OVERLAP CHECK (Rejects pillows / furniture false boxes)
# ==============================================================================
def calculate_overlap_with_person(fall_box: list, person_boxes: list) -> float:
    """
    Returns how much of RT-DETR's fall_box overlaps with a real human box (0.0 to 1.0).
    If overlap is < 0.15, RT-DETR probably detected a pillow or furniture object.
    """
    fx1, fy1, fx2, fy2 = fall_box
    fall_area = max((fx2 - fx1) * (fy2 - fy1), 1.0)

    best_overlap = 0.0
    for px1, py1, px2, py2 in person_boxes:
        inter_width = max(0.0, min(fx2, px2) - max(fx1, px1))
        inter_height = max(0.0, min(fy2, py2) - max(fy1, py1))
        inter_area = inter_width * inter_height

        overlap = inter_area / fall_area
        if overlap > best_overlap:
            best_overlap = overlap

    return float(best_overlap)


# ==============================================================================
# 4. SKELETON FEATURE EXTRACTION (For Model B)
# ==============================================================================
def extract_pose_step(
    frame_bgr: np.ndarray,
    pose_extractor,
    draw_plot: bool = True,
) -> tuple:
    """
    Runs YOLOv8n-pose on 1 frame.
    When draw_plot=True  (Image & Video tabs) -> returns (static_features, person_boxes, skeleton_frame)
    When draw_plot=False (Live Webcam worker) -> returns (static_features, person_boxes, keypoints)
    """
    image_height = float(frame_bgr.shape[0])
    pose_result = pose_extractor.predict(source=frame_bgr, conf=0.25, verbose=False)[0]
    skeleton_frame = pose_result.plot(boxes=False) if draw_plot else frame_bgr

    static_features = np.zeros(56, dtype=np.float32)

    # Check if at least 1 human skeleton with 17 keypoints was found
    has_person = (
        len(pose_result.boxes) > 0
        and pose_result.keypoints is not None
        and pose_result.keypoints.data.shape[1] == 17
    )
    if not has_person:
        if draw_plot:
            return static_features, [], skeleton_frame
        return static_features, [], None

    person_boxes = [box.cpu().numpy().tolist() for box in pose_result.boxes.xyxy]

    # Pick the highest-confidence person
    top_index = int(pose_result.boxes.conf.argmax())
    x1, y1, x2, y2 = person_boxes[top_index]
    box_width = max(float(x2 - x1), 1.0)
    box_height = max(float(y2 - y1), 1.0)
    box_diagonal = float(np.hypot(box_width, box_height))

    keypoints = pose_result.keypoints.data[top_index].cpu().numpy()  # shape: (17, 3)
    xy = keypoints[:, :2]
    conf = keypoints[:, 2]

    # Center point: Mid-Hip (joints 11 and 12)
    if conf[11] > 0.2 and conf[12] > 0.2:
        mid_hip = 0.5 * (xy[11] + xy[12])
    else:
        mid_hip = np.array([0.5 * (x1 + x2), 0.5 * (y1 + y2)], dtype=np.float32)

    # Upper point: Mid-Shoulder (joints 5 and 6)
    if conf[5] > 0.2 and conf[6] > 0.2:
        mid_shoulder = 0.5 * (xy[5] + xy[6])
    else:
        mid_shoulder = np.array([0.5 * (x1 + x2), y1 + 0.2 * box_height], dtype=np.float32)

    # Scale by torso length (clamped so foreshortened falls never divide by zero)
    torso_length = float(np.linalg.norm(mid_shoulder - mid_hip))
    scale = max(torso_length, 0.25 * box_diagonal, 20.0)

    # Normalize (x, y) positions
    norm_xy = np.clip((xy - mid_hip) / scale, -5.0, 5.0)
    norm_xy[conf < 0.15] = 0.0

    # 5 posture summary numbers
    aspect_ratio = min(box_width / box_height, 5.0)
    torso_vertical = float(np.clip((mid_hip[1] - mid_shoulder[1]) / scale, -2.0, 2.0))
    hip_y_norm = float(mid_hip[1] / max(image_height, 1.0))
    box_h_norm = float(box_height / max(image_height, 1.0))
    pose_valid = 1.0

    static_features[:34] = norm_xy.reshape(-1)
    static_features[34:51] = conf
    static_features[51:56] = [aspect_ratio, torso_vertical, hip_y_norm, box_h_norm, pose_valid]

    if draw_plot:
        return static_features, person_boxes, skeleton_frame
    return static_features, person_boxes, keypoints


def draw_live_skeleton(frame_bgr: np.ndarray, keypoints: np.ndarray | None) -> np.ndarray:
    """Fast OpenCV skeleton drawing directly onto the newest live webcam frame (~0.5 ms)."""
    canvas = frame_bgr.copy()
    if keypoints is None:
        return canvas

    # Draw bone lines
    for i, j in SKELETON_CONNECTIONS:
        if keypoints[i, 2] > 0.25 and keypoints[j, 2] > 0.25:
            pt1 = (int(keypoints[i, 0]), int(keypoints[i, 1]))
            pt2 = (int(keypoints[j, 0]), int(keypoints[j, 1]))
            cv2.line(canvas, pt1, pt2, (255, 200, 0), 2)

    # Draw joint dots
    for x, y, conf in keypoints:
        if conf > 0.25:
            cv2.circle(canvas, (int(x), int(y)), 4, (0, 255, 255), -1)

    return canvas


def predict_model_b(pose_history: list, models: dict) -> float:
    """
    Takes up to 20 frames of static pose features, adds frame-to-frame speeds
    (velocities), and returns Model B's fall probability p_B (0.0 to 1.0).
    """
    model_b = models["model_b"]
    if model_b is None or len(pose_history) == 0:
        return 0.0

    # Stack history into (L, 56); pad early frames by repeating frame 0 until we reach 20 frames
    seq_static = np.stack(pose_history, axis=0)
    if len(seq_static) < WINDOW_LENGTH:
        missing = WINDOW_LENGTH - len(seq_static)
        first_row = np.repeat(seq_static[:1], missing, axis=0)
        seq_static = np.concatenate([first_row, seq_static], axis=0)

    # Calculate velocities (current frame minus previous frame)
    vel_xy = np.zeros((WINDOW_LENGTH, 34), dtype=np.float32)
    vel_hip = np.zeros((WINDOW_LENGTH, 1), dtype=np.float32)

    for t in range(1, WINDOW_LENGTH):
        both_valid = (seq_static[t, 55] > 0.5) and (seq_static[t - 1, 55] > 0.5)
        if both_valid:
            vel_xy[t] = np.clip(seq_static[t, :34] - seq_static[t - 1, :34], -3.0, 3.0)
            vel_hip[t, 0] = np.clip(seq_static[t, 53] - seq_static[t - 1, 53], -1.0, 1.0)

    # Combine static (56) + velocity (35) = 91 features -> shape (1, 20, 91)
    window_91 = np.concatenate([seq_static, vel_xy, vel_hip], axis=1)[None, :, :]

    device = models["device"]
    with torch.no_grad():
        tensor_in = torch.from_numpy(window_91).to(device)
        prob_b = float(torch.sigmoid(model_b(tensor_in)).cpu().item())

    return prob_b


# ==============================================================================
# 5. MODEL A INFERENCE & LATE FUSION
# ==============================================================================
def run_model_a(frame_bgr: np.ndarray, person_boxes: list, models: dict) -> tuple[float, list, bool]:
    """
    Runs Model A (RT-DETR) on 1 frame.
    Returns:
      - p_A          : Highest valid fall confidence (0.0 to 1.0)
      - boxes        : List of dicts {coords, label, color_bgr} to draw on the frame
      - a_saw_person : True if Model A detected a real person (fall or nofall), False if blind
    """
    result_a = models["model_a"].predict(source=frame_bgr, conf=0.25, verbose=False)[0]

    valid_fall_scores = []
    drawn_boxes = []
    a_saw_person = False

    for box in result_a.boxes:
        coords = [int(v) for v in box.xyxy[0].cpu().numpy().tolist()]
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        if class_id == 1:  # Class 1 = "fall"
            is_real_person = True
            if len(person_boxes) > 0:
                overlap = calculate_overlap_with_person(coords, person_boxes)
                is_real_person = (overlap >= 0.15)

            if is_real_person:
                a_saw_person = True
                valid_fall_scores.append(confidence)
                drawn_boxes.append({
                    "coords": coords,
                    "label": f"A: fall ({confidence:.2f})",
                    "color": (0, 0, 255),        # Red for fall
                })
            else:
                drawn_boxes.append({
                    "coords": coords,
                    "label": f"Ignored object ({confidence:.2f})",
                    "color": (150, 150, 150),    # Grey for rejected pillow/furniture
                })

        elif confidence >= 0.40:  # Class 0 = "nofall"
            a_saw_person = True
            drawn_boxes.append({
                "coords": coords,
                "label": f"A: nofall ({confidence:.2f})",
                "color": (0, 200, 0),            # Green for nofall
            })

    p_a = max(valid_fall_scores) if len(valid_fall_scores) > 0 else 0.0
    return p_a, drawn_boxes, a_saw_person


def combine_late_fusion(
    p_a: float,
    p_b: float,
    pose_valid: float,
    a_saw_person: bool,
    mode: str,
    fusion_w: float,
) -> float:
    """
    Combines Model A and Model B scores with smart two-way fallback:
      1. If skeleton is missing (dark / occluded)        -> trust Model A (p_A)
      2. If Model A missed the person completely (new room / close-up photo) -> trust Model B (p_B)
      3. If BOTH models see the person                   -> p_final = w * p_A + (1 - w) * p_B
    """
    if mode == "Model A Only (RT-DETR)":
        return p_a

    if mode == "Model B Only (Pose + 1D-CNN)":
        return p_b

    if pose_valid < 0.5:
        return p_a

    if not a_saw_person:
        return p_b

    return float(fusion_w * p_a + (1.0 - fusion_w) * p_b)


def draw_overlays(
    base_frame_bgr: np.ndarray,
    boxes: list,
    status_text: str,
    is_fall: bool,
) -> np.ndarray:
    """Draws bounding boxes + a clean top status banner, and returns RGB image for Streamlit."""
    canvas = base_frame_bgr.copy()
    height, width = canvas.shape[:2]

    for item in boxes:
        x1, y1, x2, y2 = item["coords"]
        color = item["color"]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            canvas,
            item["label"],
            (x1, max(55, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
        )

    # Top status bar
    banner_bg = (0, 0, 180) if is_fall else (25, 25, 25)
    text_color = (255, 255, 255) if is_fall else (0, 230, 120)
    cv2.rectangle(canvas, (0, 0), (width, 42), banner_bg, -1)
    cv2.putText(canvas, status_text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.68, text_color, 2)

    # Convert OpenCV BGR -> Streamlit RGB
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def detect_single_image(
    frame_bgr: np.ndarray,
    models: dict,
    mode: str,
    fusion_w: float,
    threshold: float,
) -> dict:
    """
    FLOW 1 HELPER (Single Static Image):
    Runs BOTH Model A (RT-DETR) and Model B (Pose + 1D-CNN) + two-way Late Fusion!
    If Model A misses an unfamiliar room/close-up angle, Model B rescues it via skeleton posture.
    """
    static_feat, person_boxes, skeleton_frame = extract_pose_step(frame_bgr, models["pose_extractor"])
    p_b = predict_model_b([static_feat], models)

    if mode == "Model B Only (Pose + 1D-CNN)":
        p_a, boxes, a_saw_person = 0.0, [], False
    else:
        p_a, boxes, a_saw_person = run_model_a(frame_bgr, person_boxes, models)

    pose_valid = float(static_feat[55])
    p_final = combine_late_fusion(p_a, p_b, pose_valid, a_saw_person, mode, fusion_w)
    is_fall = (p_final >= threshold)

    # If Model A missed the box in a new room, draw YOLOv8-pose's human box instead!
    if len(boxes) == 0 and len(person_boxes) > 0:
        coords = [int(v) for v in person_boxes[0]]
        boxes.append({
            "coords": coords,
            "label": f"B: {'fall' if is_fall else 'nofall'} ({p_b:.2f})",
            "color": (0, 0, 255) if is_fall else (0, 200, 0),
        })

    label = "FALL DETECTED" if is_fall else "NO FALL"
    banner = f"{label} | A:{p_a:.2f} | B:{p_b:.2f} | Final:{p_final:.2f}"

    annotated_rgb = draw_overlays(skeleton_frame, boxes, banner, is_fall)
    return {
        "annotated_rgb": annotated_rgb,
        "is_fall": is_fall,
        "p_a": p_a,
        "p_b": p_b,
        "p_final": p_final,
    }
