"""
Live Webcam Test for Elderly Fall Detection (Models/best.pt).

How to run in your terminal:
    python "d:\TugasKuliahKevinm\Tugas Kuliah Kevin\Semester 5\DL\DeepLearningProject\src\WebcamTest.py"

Controls:
    Press 'q' or 'ESC' inside the webcam window to quit.
"""

import threading
import time
from pathlib import Path
import cv2
from ultralytics import RTDETR

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR/"Models"/"best.pt"
CONF_THRESHOLD = 0.50
CAMERA_INDEX = 0  # change to 1 if you use an external USB webcam


def main() -> None:
    print(f"Loading model: {MODEL_PATH} ...")
    model = RTDETR(str(MODEL_PATH))

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam (CAMERA_INDEX={CAMERA_INDEX}).")

    latest_frame = None
    latest_boxes = []   # list of (x1, y1, x2, y2, label_text, is_fall)
    infer_fps = 0.0
    running = True
    lock = threading.Lock()

    def detector_loop() -> None:
        """Run RT-DETR on the newest frame without freezing the live video feed."""
        nonlocal latest_boxes, infer_fps
        while running:
            with lock:
                frame_copy = None if latest_frame is None else latest_frame.copy()
            if frame_copy is None:
                time.sleep(0.02)
                continue

            t0 = time.perf_counter()
            res = model.predict(source=frame_copy, conf=CONF_THRESHOLD, verbose=False)[0]
            dt = time.perf_counter() - t0

            parsed = []
            for box in res.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                cls_name = res.names[cls_id]
                is_fall = (cls_name == "fall")
                parsed.append((x1, y1, x2, y2, f"{cls_name} {conf:.2f}", is_fall))

            with lock:
                latest_boxes = parsed
                infer_fps = 1.0 / dt if dt > 0 else 0.0

    worker = threading.Thread(target=detector_loop, daemon=True)
    worker.start()

    print("Webcam active! Step back so your full body/floor is visible. Press 'q' to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            with lock:
                latest_frame = frame
                boxes_to_draw = list(latest_boxes)
                cur_fps = infer_fps

            for x1, y1, x2, y2, label, is_fall in boxes_to_draw:
                color = (0, 0, 255) if is_fall else (0, 200, 0)  # Red for fall, Green for nofall
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, max(25, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            cv2.putText(frame, f"Detector FPS: {cur_fps:.1f} | Press 'q' to quit",
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)

            cv2.imshow("RT-DETR Fall Detection - Webcam Test", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # 'q' or ESC
                break
    finally:
        running = False
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
