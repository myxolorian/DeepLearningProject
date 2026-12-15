"""
Quick local test script for the trained RT-DETR model (Models/best.pt).

Runs inference on 6 representative unseen test images (natural light, occluded
fall, 0 lux night-vision fall, and hard ADLs like kneeling/bending), saves the
annotated images into test_outputs/, and prints predictions + local speed.

Optional usage on any custom image or video:
    python src/TestModel.py path/to/video_or_image
"""

import sys
import time
from pathlib import Path
from ultralytics import RTDETR

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "Models" / "best.pt"
TEST_IMG_DIR = PROJECT_DIR / "Dataset" / "CAUCAFALL_640_PREPROCESSED" / "images" / "test"
OUTPUT_DIR = PROJECT_DIR / "test_outputs"

# 6 unseen test samples (3 real falls + 3 hard ADLs across lit, occluded, and 0-lux night vision)
DEFAULT_SAMPLES = [
    ("Subject3_Fall_backwards_cas300118.jpg", "fall"),
    ("Subject3_Fall_sitting_css300128.jpg",   "fall (occluded)"),
    ("Subject8_Fall_forward_cfs800082.jpg",   "fall (0 lux night)"),
    ("Subject3_Kneel_ars300108.jpg",          "nofall (kneeling)"),
    ("Subject8_Pick_up_object_res800134.jpg", "nofall (0 lux bending)"),
    ("Subject8_Sit_down_ses800107.jpg",       "nofall (0 lux sitting)"),
]


def main() -> None:
    print(f"Loading model: {MODEL_PATH}")
    model = RTDETR(str(MODEL_PATH))

    # Custom image/video mode if a path is passed on the command line
    if len(sys.argv) > 1:
        source = sys.argv[1]
        model.predict(source=source, conf=0.5, project=str(OUTPUT_DIR), name="custom", exist_ok=True, save=True)
        print(f"Saved custom predictions to: {OUTPUT_DIR / 'custom'}")
        return

    image_paths = [str(TEST_IMG_DIR / fname) for fname, _ in DEFAULT_SAMPLES]

    # Warm-up 1 frame so timing reflects steady-state local speed
    model.predict(source=image_paths[0], conf=0.5, verbose=False)

    start = time.perf_counter()
    results = model.predict(
        source=image_paths,
        conf=0.5,
        project=str(OUTPUT_DIR),
        name="sample_test",
        exist_ok=True,
        save=True,
        verbose=False,
    )
    elapsed = time.perf_counter() - start

    print("\n=== Unseen Test Sample Predictions ===")
    for (fname, gt_desc), res in zip(DEFAULT_SAMPLES, results):
        if len(res.boxes) == 0:
            pred_str = "no box detected"
        else:
            top_idx = int(res.boxes.conf.argmax())
            cls_id = int(res.boxes.cls[top_idx])
            conf = float(res.boxes.conf[top_idx])
            cls_name = res.names[cls_id]
            pred_str = f"{cls_name:6s} (conf={conf:.3f})"
        print(f"  {fname:40s} | True: {gt_desc:22s} | Pred: {pred_str}")

    ms_per_img = (elapsed / len(image_paths)) * 1000
    fps = len(image_paths) / elapsed
    print(f"\nLocal CPU Speed : {ms_per_img:.1f} ms/frame (~{fps:.1f} FPS)")
    print(f"Saved images to : {OUTPUT_DIR / 'sample_test'}")


if __name__ == "__main__":
    main()
