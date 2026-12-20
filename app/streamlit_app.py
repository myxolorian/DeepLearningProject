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
    draw_live_skeleton,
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

    # Step 3: Show a simple progress bar while processing (no laggy frame-by-frame slideshow)
    progress_text = st.empty()
    progress_bar = st.progress(0)

    # Buffers sized to the video's original FPS (2 seconds for pose motion, 1 second for fall window)
    two_sec_len = max(WINDOW_LENGTH, round(2.0 * video_fps))
    one_sec_len = max(10, round(1.0 * video_fps))
    needed_hits = max(1, round((min_fall_frames / 10.0) * one_sec_len))

    pose_history = deque(maxlen=two_sec_len)
    fall_window = deque(maxlen=one_sec_len)
    score_log = []
    fall_detected_in_video = False

    # Step 4: Process every frame and write it into the full-speed output video
    frame_number = 0
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            # 4a. Model B: extract skeleton and score the last 2 seconds of motion
            static_feat, person_boxes, skeleton_frame = extract_pose_step(
                frame_bgr, models["pose_extractor"]
            )
            pose_history.append(static_feat)

            history_list = list(pose_history)
            if len(history_list) > WINDOW_LENGTH:
                indices = np.linspace(0, len(history_list) - 1, WINDOW_LENGTH, dtype=int)
                twenty_frames = [history_list[i] for i in indices]
            else:
                twenty_frames = history_list

            p_b = predict_model_b(twenty_frames, models)

            # 4b. Model A: run RT-DETR (skip if user selected Model B Only)
            if detection_mode == "Model B Only (Pose + 1D-CNN)":
                p_a = 0.0
                boxes = []
                a_saw_person = False
            else:
                p_a, boxes, a_saw_person = run_model_a(frame_bgr, person_boxes, models)

            # 4c. Late Fusion + 1-second fall confirmation window
            pose_valid = float(static_feat[55])
            p_final = combine_late_fusion(
                p_a, p_b, pose_valid, a_saw_person, detection_mode, fusion_w
            )

            is_frame_fall = (p_final >= decision_threshold)
            fall_window.append(1 if is_frame_fall else 0)

            window_hits = sum(fall_window)
            is_confirmed_fall = (window_hits >= needed_hits)
            if is_confirmed_fall:
                fall_detected_in_video = True

            # If Model A drew no box, draw Model B's person box instead
            if len(boxes) == 0 and len(person_boxes) > 0:
                box_color = (0, 0, 255) if is_frame_fall else (0, 200, 0)
                box_label = f"B: {'fall' if is_frame_fall else 'nofall'} ({p_b:.2f})"
                boxes = [{"coords": [int(v) for v in person_boxes[0]], "label": box_label, "color": box_color}]

            # 4d. Draw banner + boxes and write frame to the full-speed output .mp4
            status_word = "FALL!" if is_confirmed_fall else "NO FALL"
            banner_text = f"A:{p_a:.2f} | B:{p_b:.2f} | Final:{p_final:.2f} | {status_word} ({window_hits}/{one_sec_len})"
            output_rgb = draw_overlays(skeleton_frame, boxes, banner_text, is_confirmed_fall)
            writer.write(cv2.cvtColor(output_rgb, cv2.COLOR_RGB2BGR))

            score_log.append({
                "Model A (RT-DETR)": p_a,
                "Model B (Pose 1D-CNN)": p_b,
                "Final Score": p_final,
            })

            frame_number += 1
            progress_text.text(f"Analyzing video: Frame {frame_number} / {total_frames}")
            progress_bar.progress(min(1.0, frame_number / max(total_frames, 1)))
    finally:
        cap.release()
        writer.release()

    progress_text.empty()

    # Step 5: Display the FULL normal-speed output video + summary + chart
    if fall_detected_in_video:
        st.error("Clip Summary: A FALL event was detected in this video.")
    else:
        st.success("Clip Summary: No fall event detected in this video.")

    with open(temp_out.name, "rb") as vf:
        video_bytes = vf.read()

    col_video, col_chart = st.columns([3, 2])
    with col_video:
        st.markdown("#### Full Detected Video (Normal Speed)")
        st.video(video_bytes)
        st.download_button(
            label="Download Annotated Video (.mp4)",
            data=video_bytes,
            file_name="fall_detection_output.mp4",
            mime="video/mp4",
        )
    with col_chart:
        st.markdown("#### Fall Probability Over Time")
        st.line_chart(pd.DataFrame(score_log), height=320)


# ==============================================================================
# FLOW 3: LIVE WEBCAM INPUT -> SMOOTH 30-FPS DISPLAY + BACKGROUND AI WORKERS
# ==============================================================================
def run_live_webcam_flow() -> None:
    st.subheader("3. Live Webcam Fall Detection (Smooth Real-Time)")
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

    # Step 2: Open webcam at lightweight 640x480 @ 30 FPS (CAP_DSHOW avoids Windows camera buffer lag)
    cap = cv2.VideoCapture(int(camera_index), cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(int(camera_index))
    if not cap.isOpened():
        st.error(f"Could not open webcam index {camera_index}. Try switching Camera Device to 1.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    # UI placeholders
    status_box = st.empty()
    col_video, col_chart = st.columns([3, 2])
    video_box = col_video.empty()
    metrics_box = col_chart.empty()
    chart_box = col_chart.empty()

    # Step 3: Shared state between the fast 30-FPS camera loop and the 2 background AI workers
    shared = {
        "running": True,
        "latest_frame": None,
        "keypoints": None,
        "person_boxes": [],
        "boxes_to_draw": [],
        "p_a": 0.0,
        "p_b": 0.0,
        "p_final": 0.0,
        "a_saw_person": False,
        "window_hits": 0,
        "is_fall": False,
    }
    lock = threading.Lock()
    pose_history = deque(maxlen=WINDOW_LENGTH)
    fall_window = deque(maxlen=10)
    score_history = deque(maxlen=50)

    # Background Worker A: Runs fast Pose + Model B at 10 FPS (never blocks camera video!)
    def background_pose_and_model_b() -> None:
        while shared["running"]:
            t_start = time.perf_counter()

            with lock:
                frame_copy = None if shared["latest_frame"] is None else shared["latest_frame"].copy()

            if frame_copy is None:
                time.sleep(0.02)
                continue

            static_feat, person_boxes, keypoints = extract_pose_step(
                frame_copy, models["pose_extractor"], draw_plot=False
            )
            pose_history.append(static_feat)
            p_b_val = predict_model_b(list(pose_history), models)

            with lock:
                shared["keypoints"] = keypoints
                shared["person_boxes"] = person_boxes
                shared["p_b"] = p_b_val

                if detection_mode == "Model B Only (Pose + 1D-CNN)":
                    p_a_val, a_saw = 0.0, False
                    boxes_draw = []
                else:
                    p_a_val = shared["p_a"]
                    a_saw = shared["a_saw_person"]
                    boxes_draw = list(shared["boxes_to_draw"])

                pose_valid = float(static_feat[55])
                p_fin = combine_late_fusion(
                    p_a_val, p_b_val, pose_valid, a_saw, detection_mode, fusion_w
                )

                is_frame_fall = (p_fin >= decision_threshold)
                fall_window.append(1 if is_frame_fall else 0)
                hits = sum(fall_window)
                confirmed = (hits >= min_fall_frames)

                if len(boxes_draw) == 0 and len(person_boxes) > 0:
                    box_col = (0, 0, 255) if is_frame_fall else (0, 200, 0)
                    box_lbl = f"B: {'fall' if is_frame_fall else 'nofall'} ({p_b_val:.2f})"
                    boxes_draw = [{"coords": [int(v) for v in person_boxes[0]], "label": box_lbl, "color": box_col}]

                shared["p_final"] = p_fin
                shared["window_hits"] = hits
                shared["is_fall"] = confirmed
                shared["boxes_to_draw"] = boxes_draw

                score_history.append({
                    "Model A (RT-DETR)": p_a_val,
                    "Model B (Pose 1D-CNN)": p_b_val,
                    "Final Score": p_fin,
                })

            # Pace at ~10 FPS (0.10s per step) so Model B velocity scale stays exact
            elapsed = time.perf_counter() - t_start
            if elapsed < 0.10:
                time.sleep(0.10 - elapsed)

    # Background Worker B: Runs heavy Model A (RT-DETR) with a short rest so CPU stays smooth
    def background_model_a() -> None:
        while shared["running"]:
            if detection_mode == "Model B Only (Pose + 1D-CNN)":
                time.sleep(0.15)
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
                shared["boxes_to_draw"] = boxes_val
                shared["a_saw_person"] = saw_val

            # Brief 0.15s breather so Model A doesn't hog 100% of CPU cores
            time.sleep(0.15)

    threading.Thread(target=background_pose_and_model_b, daemon=True).start()
    threading.Thread(target=background_model_a, daemon=True).start()

    # Step 4: Fast 30-FPS camera display loop (0 ms AI waiting!)
    last_chart_refresh = 0.0
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                st.warning("Webcam stream ended.")
                break

            with lock:
                shared["latest_frame"] = frame_bgr
                keypoints = shared["keypoints"]
                boxes_draw = list(shared["boxes_to_draw"])
                p_a = shared["p_a"]
                p_b = shared["p_b"]
                p_final = shared["p_final"]
                hits = shared["window_hits"]
                is_fall = shared["is_fall"]

            # Draw latest skeleton & boxes directly onto the brand-new camera frame (~1 ms)
            live_canvas = draw_live_skeleton(frame_bgr, keypoints)
            state_word = "FALL!" if is_fall else "NO FALL"
            banner = f"A:{p_a:.2f} | B:{p_b:.2f} | Final:{p_final:.2f} | {state_word} ({hits}/10)"
            output_rgb = draw_overlays(live_canvas, boxes_draw, banner, is_fall)

            video_box.image(output_rgb, use_container_width=True)

            # Refresh the chart & status cards only once every 0.8s so the browser never stutters!
            now = time.perf_counter()
            if (now - last_chart_refresh) >= 0.80:
                last_chart_refresh = now
                if is_fall:
                    status_box.error(f"LIVE STATUS: FALL DETECTED ({hits}/10 frames)")
                else:
                    status_box.success(f"LIVE STATUS: NO FALL ({hits}/10 frames)")

                metrics_box.markdown(
                    f"**Live Scores** — Model A: `{p_a:.2f}` | Model B: `{p_b:.2f}` | **Final: `{p_final:.2f}`**"
                )
                if len(score_history) > 1:
                    chart_box.line_chart(pd.DataFrame(list(score_history)), height=240)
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
