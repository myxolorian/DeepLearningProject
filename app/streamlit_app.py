"""
streamlit_app.py — Elderly Fall Detection Web Application (Streamlit).

How to launch this app from PowerShell / Terminal:
    streamlit run "d:\TugasKuliahKevinm\Tugas Kuliah Kevin\Semester 5\DL\DeepLearningProject\app\streamlit_app.py"

Code Map (Easy to Read Top-to-Bottom):
  - SETUP & SIDEBAR : Loads Model A + Model B once and shows simple settings
  - FLOW 1          : run_image_upload_flow()  -> Media Upload  to Image Output
  - FLOW 2          : run_video_upload_flow()  -> Video Upload  to Video & Chart Output
  - FLOW 3          : run_live_webcam_flow()   -> Webcam Input  to Live Fall Detection
"""

import tempfile
import threading
import time
from collections import deque
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from detector import (
    WINDOW_LENGTH,
    combine_late_fusion,
    detect_single_image,
    draw_overlays,
    extract_pose_step,
    load_models,
    predict_model_b,
    run_model_a,
)


# ==============================================================================
# PAGE SETUP & CACHED MODEL LOADING
# ==============================================================================
st.set_page_config(page_title="Elderly Fall Detection", layout="wide")


@st.cache_resource
def get_cached_models() -> dict:
    """Load AI models only ONCE so switching tabs or clicking buttons stays instant."""
    return load_models()


models = get_cached_models()


# ==============================================================================
# SIDEBAR SETTINGS
# ==============================================================================
st.sidebar.header("Detection Settings")

detection_mode = st.sidebar.selectbox(
    "Model Mode",
    options=[
        "Combined (Late Fusion A + B)",
        "Model B Only (Pose + 1D-CNN)",
        "Model A Only (RT-DETR)",
    ],
    index=0,
    help="Late Fusion blends spatial RT-DETR (Model A) with temporal Pose 1D-CNN (Model B).",
)

# Default w = 0.45 balances Model A appearance with Model B's strong cross-room recall
fusion_w = st.sidebar.slider(
    "Late Fusion Weight (w for Model A)",
    min_value=0.0,
    max_value=1.0,
    value=0.45,
    step=0.05,
    help="p_final = w * p_A + (1 - w) * p_B. Lower w trusts temporal skeleton motion more.",
)

decision_threshold = st.sidebar.slider(
    "Fall Confidence Threshold",
    min_value=0.30,
    max_value=0.80,
    value=0.50,
    step=0.05,
)

min_fall_frames = st.sidebar.slider(
    "Frames Needed in 10-Frame Window",
    min_value=3,
    max_value=10,
    value=8,
    step=1,
    help="8 means at least 8 of the last 10 sampled frames (~1s) must detect a fall.",
)

st.sidebar.caption(f"Running on device: **{models['device'].upper()}**")


# ==============================================================================
# FLOW 1: IMAGE UPLOAD -> DETECTION -> OUTPUT
# ==============================================================================
def run_image_upload_flow() -> None:
    st.subheader("1. Image Upload Detection")
    st.write("Upload a photo to check for a fall using **Model A (RT-DETR) + Model B (Pose 1D-CNN)**.")

    # Step 1: Upload image file
    uploaded_image = st.file_uploader("Choose an image (.jpg, .jpeg, .png)", type=["jpg", "jpeg", "png"])
    if uploaded_image is None:
        return

    # Step 2: Convert uploaded file bytes into an OpenCV BGR image
    file_bytes = np.frombuffer(uploaded_image.read(), dtype=np.uint8)
    frame_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    original_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    # Step 3: Run BOTH Model A + Model B Late Fusion
    result = detect_single_image(
        frame_bgr,
        models,
        mode=detection_mode,
        fusion_w=fusion_w,
        threshold=decision_threshold,
    )

    # Step 4: Display side-by-side input vs output + clear status banner
    score_summary = (
        f"Model A: {result['p_a']:.2f} | Model B: {result['p_b']:.2f} | "
        f"Final Score: {result['p_final']:.2f}"
    )
    if result["is_fall"]:
        st.error(f"FALL DETECTED — {score_summary}")
    else:
        st.success(f"NO FALL — {score_summary}")

    col_left, col_right = st.columns(2)
    with col_left:
        st.image(original_rgb, caption="Uploaded Input Image", use_container_width=True)
    with col_right:
        st.image(result["annotated_rgb"], caption="Detection Output", use_container_width=True)


# ==============================================================================
# FLOW 2: VIDEO UPLOAD -> FULL NATIVE FPS ANALYSIS -> VIDEO & CHART OUTPUT
# ==============================================================================
def run_video_upload_flow() -> None:
    st.subheader("2. Video Upload Detection (Full Native FPS)")
    st.write("Analyzes **every frame** at the video's original FPS and generates a normal-speed output video.")

    # Step 1: Upload video file
    uploaded_video = st.file_uploader("Choose a video (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"])
    if uploaded_video is None:
        return

    if not st.button("Start Video Detection", type="primary"):
        return

    # Step 2: Save uploaded video bytes into a temporary file so OpenCV can read frames
    temp_in = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    temp_in.write(uploaded_video.read())
    temp_in.close()

    cap = cv2.VideoCapture(temp_in.name)
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)

    st.caption(f"Video Info: **{width}x{height}** at **{video_fps:.1f} FPS** ({total_frames} frames)")

    # Prepare output video writer at the exact original FPS (try browser H.264 'avc1', fallback 'mp4v')
    temp_out = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    temp_out.close()
    writer = cv2.VideoWriter(temp_out.name, cv2.VideoWriter_fourcc(*"avc1"), video_fps, (width, height))
    if not writer.isOpened():
        writer = cv2.VideoWriter(temp_out.name, cv2.VideoWriter_fourcc(*"mp4v"), video_fps, (width, height))

    # Step 3: Create empty UI placeholders that update live as each frame is analyzed
    status_box = st.empty()
    col_video, col_chart = st.columns([3, 2])
    video_box = col_video.empty()
    metrics_box = col_chart.empty()
    chart_box = col_chart.empty()
    progress_bar = st.progress(0)

    # Scale rolling buffers to the video's native FPS (2.0s motion buffer + 1.0s alert window)
    two_sec_frames = max(WINDOW_LENGTH, round(2.0 * video_fps))
    one_sec_frames = max(10, round(1.0 * video_fps))
    needed_fall_frames = max(1, round((min_fall_frames / 10.0) * one_sec_frames))

    pose_history = deque(maxlen=two_sec_frames)
    fall_window = deque(maxlen=one_sec_frames)
    score_log = []
    ever_triggered_fall = False

    # Step 4: Analyze EVERY single frame at native FPS (no skipped frames)
    frame_index = 0
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            # 4a. Extract skeleton + pick 20 evenly-spaced frames over the last 2.0s for Model B
            static_feat, person_boxes, skeleton_frame = extract_pose_step(
                frame_bgr, models["pose_extractor"]
            )
            pose_history.append(static_feat)

            history_list = list(pose_history)
            if len(history_list) > WINDOW_LENGTH:
                pick_idx = np.linspace(0, len(history_list) - 1, WINDOW_LENGTH, dtype=int)
                sampled_20 = [history_list[i] for i in pick_idx]
            else:
                sampled_20 = history_list
            p_b = predict_model_b(sampled_20, models)

            # 4b. Run Model A (RT-DETR) unless user chose Model B Only
            if detection_mode == "Model B Only (Pose + 1D-CNN)":
                p_a, boxes, a_saw_person = 0.0, [], False
            else:
                p_a, boxes, a_saw_person = run_model_a(frame_bgr, person_boxes, models)

            # 4c. Combine scores + check 1.0-second sliding window
            pose_valid = float(static_feat[55])
            p_final = combine_late_fusion(
                p_a, p_b, pose_valid, a_saw_person, detection_mode, fusion_w
            )

            is_frame_fall = 1 if (p_final >= decision_threshold) else 0
            fall_window.append(is_frame_fall)

            window_hits = sum(fall_window)
            is_confirmed_fall = (window_hits >= needed_fall_frames)
            if is_confirmed_fall:
                ever_triggered_fall = True

            if len(boxes) == 0 and len(person_boxes) > 0:
                boxes = [{
                    "coords": [int(v) for v in person_boxes[0]],
                    "label": f"B: {'fall' if is_frame_fall else 'nofall'} ({p_b:.2f})",
                    "color": (0, 0, 255) if is_frame_fall else (0, 200, 0),
                }]

            # 4d. Draw output frame, write to full-FPS output video, and update UI
            state_label = "FALL!" if is_confirmed_fall else "NO FALL"
            banner_text = (
                f"A:{p_a:.2f} | B:{p_b:.2f} | Final:{p_final:.2f} | "
                f"{state_label} ({window_hits}/{one_sec_frames})"
            )
            output_rgb = draw_overlays(skeleton_frame, boxes, banner_text, is_confirmed_fall)
            writer.write(cv2.cvtColor(output_rgb, cv2.COLOR_RGB2BGR))

            video_box.image(output_rgb, use_container_width=True)

            if is_confirmed_fall:
                status_box.error(f"CURRENT STATUS: FALL DETECTED ({window_hits}/{one_sec_frames} frames)")
            else:
                status_box.success(f"CURRENT STATUS: NO FALL ({window_hits}/{one_sec_frames} frames)")

            score_log.append({"Model A (RT-DETR)": p_a, "Model B (Pose 1D-CNN)": p_b, "Final Score": p_final})
            metrics_box.markdown(
                f"**Frame {frame_index + 1}/{total_frames}** — "
                f"Model A: `{p_a:.2f}` | Model B: `{p_b:.2f}` | **Final: `{p_final:.2f}`**"
            )
            chart_box.line_chart(pd.DataFrame(score_log), height=240)

            progress_bar.progress(min(1.0, (frame_index + 1) / max(total_frames, 1)))
            frame_index += 1
    finally:
        cap.release()
        writer.release()

    # Step 5: Final clip summary + full normal-FPS video playback & download!
    if ever_triggered_fall:
        st.error("Clip Summary: A FALL event was detected in this video.")
    else:
        st.success("Clip Summary: No fall event detected in this video.")

    st.markdown("#### Full-Speed Output Video (Original FPS)")
    with open(temp_out.name, "rb") as vf:
        video_bytes = vf.read()
    st.video(video_bytes)
    st.download_button(
        label="Download Annotated Video (.mp4)",
        data=video_bytes,
        file_name="fall_detection_output.mp4",
        mime="video/mp4",
    )


# ==============================================================================
# FLOW 3: LIVE WEBCAM INPUT -> REAL-TIME DETECTION -> LIVE OUTPUT
# ==============================================================================
def run_live_webcam_flow() -> None:
    st.subheader("3. Live Webcam Fall Detection")
    st.write(
        "Tip: Tilt your camera slightly down and step back ~2–3 meters so your **full body and floor** are visible."
    )

    # Step 1: Camera selection & On/Off switch
    col_cam, col_switch = st.columns([1, 2])
    camera_index = col_cam.selectbox("Camera Device", options=[0, 1], index=0)
    webcam_on = col_switch.toggle("Start Live Webcam", value=False)

    if not webcam_on:
        st.info("Turn ON **Start Live Webcam** above to begin real-time detection.")
        return

    # Step 2: Open physical webcam
    cap = cv2.VideoCapture(int(camera_index))
    if not cap.isOpened():
        st.error(f"Could not open webcam index {camera_index}. Try switching Camera Device to 1.")
        return

    # UI placeholders for live webcam video, status banner, and live probability chart
    status_box = st.empty()
    col_video, col_chart = st.columns([3, 2])
    video_box = col_video.empty()
    metrics_box = col_chart.empty()
    chart_box = col_chart.empty()

    # Step 3: Shared variables so slow CPU Model A runs in the background without freezing the webcam!
    shared = {
        "running": True,
        "latest_frame": None,
        "person_boxes": [],
        "p_a": 0.0,
        "boxes_a": [],
        "a_saw_person": False,
    }
    lock = threading.Lock()

    def background_model_a_worker() -> None:
        """Runs RT-DETR (Model A) continuously on the newest camera frame."""
        while shared["running"]:
            if detection_mode == "Model B Only (Pose + 1D-CNN)":
                time.sleep(0.1)
                continue

            with lock:
                frame_copy = None if shared["latest_frame"] is None else shared["latest_frame"].copy()
                p_boxes_copy = list(shared["person_boxes"])

            if frame_copy is None:
                time.sleep(0.03)
                continue

            p_a_val, boxes_val, saw_val = run_model_a(frame_copy, p_boxes_copy, models)
            with lock:
                shared["p_a"] = p_a_val
                shared["boxes_a"] = boxes_val
                shared["a_saw_person"] = saw_val

    worker = threading.Thread(target=background_model_a_worker, daemon=True)
    worker.start()

    # Step 4: Main 10 FPS loop (reads camera -> runs fast Pose + Model B -> fuses with latest Model A)
    pose_history = deque(maxlen=WINDOW_LENGTH)
    fall_window = deque(maxlen=10)
    score_history = deque(maxlen=60)  # show last ~6 seconds on the live chart
    last_pose_time = 0.0

    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                st.warning("Webcam stream ended.")
                break

            now = time.perf_counter()

            # Sample skeleton motion every 0.10s (10 FPS) to match Model B's training speed!
            if (now - last_pose_time) >= 0.10:
                last_pose_time = now

                # 4a. Fast skeleton extraction + Model B (2.0-second motion 1D-CNN)
                static_feat, person_boxes, skeleton_frame = extract_pose_step(
                    frame_bgr, models["pose_extractor"]
                )
                pose_history.append(static_feat)
                p_b = predict_model_b(list(pose_history), models)

                # 4b. Share newest frame with Model A worker & read latest Model A output
                with lock:
                    shared["latest_frame"] = frame_bgr
                    shared["person_boxes"] = person_boxes
                    p_a = shared["p_a"]
                    boxes_a = list(shared["boxes_a"])
                    a_saw_person = shared["a_saw_person"]

                if detection_mode == "Model B Only (Pose + 1D-CNN)":
                    p_a, boxes_a, a_saw_person = 0.0, [], False

                # 4c. Late Fusion + 8-of-10 sliding window
                pose_valid = float(static_feat[55])
                p_final = combine_late_fusion(
                    p_a, p_b, pose_valid, a_saw_person, detection_mode, fusion_w
                )

                is_frame_fall = 1 if (p_final >= decision_threshold) else 0
                fall_window.append(is_frame_fall)
                window_hits = sum(fall_window)
                is_fall = (window_hits >= min_fall_frames)

                if len(boxes_a) == 0 and len(person_boxes) > 0:
                    boxes_a = [{
                        "coords": [int(v) for v in person_boxes[0]],
                        "label": f"B: {'fall' if is_frame_fall else 'nofall'} ({p_b:.2f})",
                        "color": (0, 0, 255) if is_frame_fall else (0, 200, 0),
                    }]

                # 4d. Draw live frame and update Streamlit display
                state_label = "FALL!" if is_fall else "NO FALL"
                banner_text = (
                    f"A:{p_a:.2f} | B:{p_b:.2f} | Final:{p_final:.2f} | "
                    f"{state_label} ({window_hits}/10)"
                )
                output_rgb = draw_overlays(skeleton_frame, boxes_a, banner_text, is_fall)
                video_box.image(output_rgb, use_container_width=True)

                if is_fall:
                    status_box.error(f"LIVE STATUS: FALL DETECTED ({window_hits}/10 frames)")
                else:
                    status_box.success(f"LIVE STATUS: NO FALL ({window_hits}/10 frames)")

                score_history.append({
                    "Model A (RT-DETR)": p_a,
                    "Model B (Pose 1D-CNN)": p_b,
                    "Final Score": p_final,
                })
                metrics_box.markdown(
                    f"**Live Scores** — Model A: `{p_a:.2f}` | Model B: `{p_b:.2f}` | **Final: `{p_final:.2f}`**"
                )
                chart_box.line_chart(pd.DataFrame(list(score_history)), height=240)
            else:
                time.sleep(0.01)
    finally:
        shared["running"] = False
        cap.release()


# ==============================================================================
# MAIN APP HEADER & 3 FEATURE TABS
# ==============================================================================
st.title("Elderly Fall Detection System")
st.caption("Model A: RT-DETR-L (Spatial Detector) + Model B: YOLOv8n-pose & Temporal 1D-CNN (2.0s Motion Sequence)")

tab_image, tab_video, tab_webcam = st.tabs([
    "1. Image Upload",
    "2. Video Upload",
    "3. Live Webcam",
])

with tab_image:
    run_image_upload_flow()

with tab_video:
    run_video_upload_flow()

with tab_webcam:
    run_live_webcam_flow()
