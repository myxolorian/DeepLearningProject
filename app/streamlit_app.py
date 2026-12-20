"""
streamlit_app.py — Elderly Fall Detection Web Application (Pure RT-DETR).

How to run in PowerShell / Terminal:
    streamlit run "d:\TugasKuliahKevinm\Tugas Kuliah Kevin\Semester 5\DL\DeepLearningProject\app\streamlit_app.py"

Code Structure (Easy to Read Top-to-Bottom):
  - SETUP & SIDEBAR : Loads Models/best.pt once and sets threshold + 8/10 window
  - FLOW 1          : run_image_upload_flow()  -> Image Upload  to Image Output
  - FLOW 2          : run_video_upload_flow()  -> Video Upload  to Full-Speed Video Output
  - FLOW 3          : run_live_webcam_flow()   -> Live Webcam   to Smooth Real-Time Detection
"""

import tempfile
import threading
import time
from collections import deque
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from detector import draw_boxes_and_banner, load_model, parse_prediction


# ==============================================================================
# PAGE SETUP & MODEL LOADING
# ==============================================================================
st.set_page_config(page_title="Elderly Fall Detection (RT-DETR)", layout="wide")


@st.cache_resource
def get_cached_model():
    """Load RT-DETR only once so the app stays fast when clicking tabs/sliders."""
    return load_model()


model, device = get_cached_model()


# ==============================================================================
# SIDEBAR SETTINGS
# ==============================================================================
st.sidebar.header("Detection Settings")

conf_threshold = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.30,
    max_value=0.85,
    value=0.50,
    step=0.05,
    help="Minimum confidence required for RT-DETR to draw a bounding box.",
)

min_fall_frames = st.sidebar.slider(
    "Fall Frames Needed (out of 10)",
    min_value=3,
    max_value=10,
    value=8,
    step=1,
    help="8 means at least 8 of the last 10 sampled frames (~1s) must detect 'fall' (matches Colab evaluation).",
)

st.sidebar.caption(f"Model: **RT-DETR-L (`best.pt`)**")
st.sidebar.caption(f"Running on device: **{device.upper()}**")


# ==============================================================================
# FLOW 1: IMAGE UPLOAD -> RT-DETR -> IMAGE OUTPUT
# ==============================================================================
def run_image_upload_flow() -> None:
    st.subheader("1. Image Upload Detection")
    st.write("Upload a photo to detect `fall` or `nofall` using **RT-DETR (`best.pt`)**.")

    # Step 1: Upload image
    uploaded_image = st.file_uploader("Choose an image (.jpg, .jpeg, .png)", type=["jpg", "jpeg", "png"])
    if uploaded_image is None:
        return

    # Step 2: Decode uploaded bytes into an OpenCV image
    file_bytes = np.frombuffer(uploaded_image.read(), dtype=np.uint8)
    frame_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    original_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    # Step 3: Run RT-DETR inference
    result = model.predict(source=frame_bgr, conf=conf_threshold, device=device, verbose=False)[0]
    fall_conf, boxes = parse_prediction(result)
    is_fall = (fall_conf >= conf_threshold)

    # Step 4: Draw boxes and display side-by-side result
    status_word = "FALL DETECTED" if is_fall else "NO FALL"
    banner = f"{status_word} | Fall Confidence: {fall_conf:.2f}"
    output_rgb = draw_boxes_and_banner(frame_bgr, boxes, banner, is_fall)

    if is_fall:
        st.error(f"FALL DETECTED — Confidence: {fall_conf:.2f}")
    else:
        st.success(f"NO FALL — Fall Confidence: {fall_conf:.2f}")

    col_left, col_right = st.columns(2)
    with col_left:
        st.image(original_rgb, caption="Uploaded Input Image", use_container_width=True)
    with col_right:
        st.image(output_rgb, caption="RT-DETR Output", use_container_width=True)


# ==============================================================================
# FLOW 2: VIDEO UPLOAD -> BATCHED 10-FPS AI (LIKE COLAB) -> FULL-SPEED VIDEO
# ==============================================================================
def run_video_upload_flow() -> None:
    st.subheader("2. Video Upload Detection")
    st.write(
        "Processes the video using **10-FPS batched inference** (matching your Colab evaluation) "
        "and outputs the **full normal-speed video**."
    )

    # Step 1: Upload video
    uploaded_video = st.file_uploader("Choose a video (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"])
    if uploaded_video is None:
        return

    if not st.button("Start Video Detection", type="primary"):
        return

    # Step 2: Save uploaded video to a temporary file and read all frames
    temp_in = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    temp_in.write(uploaded_video.read())
    temp_in.close()

    cap = cv2.VideoCapture(temp_in.name)
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, round(video_fps / 10.0))  # run AI ~10 times per second (fast like Colab!)

    all_frames = []
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        all_frames.append(frame_bgr)
    cap.release()

    total_frames = len(all_frames)
    st.caption(f"Video Info: **{width}x{height}** at **{video_fps:.1f} FPS** ({total_frames} frames)")

    # Step 3: Run RT-DETR in batches of 16 on the 10-FPS sampled frames (much faster on GPU!)
    sampled_indices = list(range(0, total_frames, step))
    sampled_frames = [all_frames[i] for i in sampled_indices]
    detections_by_sample = {}

    progress_text = st.empty()
    progress_bar = st.progress(0)

    batch_size = 16
    for start_i in range(0, len(sampled_frames), batch_size):
        batch = sampled_frames[start_i : start_i + batch_size]
        results = model.predict(source=batch, conf=conf_threshold, device=device, verbose=False)

        for offset, res in enumerate(results):
            frame_idx = sampled_indices[start_i + offset]
            detections_by_sample[frame_idx] = parse_prediction(res)

        done_count = min(start_i + batch_size, len(sampled_frames))
        progress_text.text(f"Running RT-DETR batch detection: {done_count} / {len(sampled_frames)} sampled frames...")
        progress_bar.progress(done_count / max(len(sampled_frames), 1))

    # Step 4: Apply the 8-of-10 sliding window and write ALL frames at original FPS
    temp_out = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    temp_out.close()
    writer = cv2.VideoWriter(temp_out.name, cv2.VideoWriter_fourcc(*"avc1"), video_fps, (width, height))
    if not writer.isOpened():
        writer = cv2.VideoWriter(temp_out.name, cv2.VideoWriter_fourcc(*"mp4v"), video_fps, (width, height))

    fall_window = deque(maxlen=10)
    current_boxes = []
    current_conf = 0.0
    is_confirmed_fall = False
    fall_detected_in_video = False
    score_log = []

    for idx, frame_bgr in enumerate(all_frames):
        if idx in detections_by_sample:
            current_conf, current_boxes = detections_by_sample[idx]
            fall_window.append(1 if current_conf >= conf_threshold else 0)
            is_confirmed_fall = (sum(fall_window) >= min_fall_frames)
            if is_confirmed_fall:
                fall_detected_in_video = True
            score_log.append({"Fall Confidence (RT-DETR)": current_conf})

        hits = sum(fall_window)
        status_word = "FALL!" if is_confirmed_fall else "NO FALL"
        banner = f"Conf: {current_conf:.2f} | {status_word} ({hits}/10)"

        output_rgb = draw_boxes_and_banner(frame_bgr, current_boxes, banner, is_confirmed_fall)
        writer.write(cv2.cvtColor(output_rgb, cv2.COLOR_RGB2BGR))

    writer.release()
    progress_text.empty()

    # Step 5: Display full normal-speed output video + probability chart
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
            file_name="rtdetr_fall_output.mp4",
            mime="video/mp4",
        )
    with col_chart:
        st.markdown("#### Fall Confidence Over Time (10 FPS)")
        st.line_chart(pd.DataFrame(score_log), height=320)


# ==============================================================================
# FLOW 3: LIVE WEBCAM -> SMOOTH 30-FPS DISPLAY + BACKGROUND RT-DETR WORKER
# ==============================================================================
def run_live_webcam_flow() -> None:
    st.subheader("3. Live Webcam Fall Detection")
    st.write(
        "Tip: Tilt your camera slightly down and step back ~2–3 meters so your **full body and floor** are visible."
    )

    # Step 1: Select camera & turn webcam ON/OFF
    col_cam, col_switch = st.columns([1, 2])
    camera_index = col_cam.selectbox("Camera Device", options=[0, 1], index=0)
    webcam_on = col_switch.toggle("Start Live Webcam", value=False)

    if not webcam_on:
        st.info("Turn ON **Start Live Webcam** above to begin real-time detection.")
        return

    # Step 2: Open webcam at 640x480 @ 30 FPS (CAP_DSHOW removes Windows buffer lag)
    cap = cv2.VideoCapture(int(camera_index), cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(int(camera_index))
    if not cap.isOpened():
        st.error(f"Could not open webcam index {camera_index}. Try Camera Device 1.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    status_box = st.empty()
    col_video, col_chart = st.columns([3, 2])
    video_box = col_video.empty()
    metrics_box = col_chart.empty()
    chart_box = col_chart.empty()

    # Step 3: Background worker runs RT-DETR without ever freezing the 30-FPS camera video
    shared = {
        "running": True,
        "latest_frame": None,
        "boxes": [],
        "fall_conf": 0.0,
        "hits": 0,
        "is_fall": False,
    }
    lock = threading.Lock()
    fall_window = deque(maxlen=10)
    score_history = deque(maxlen=50)

    def rtdetr_worker() -> None:
        while shared["running"]:
            t0 = time.perf_counter()

            with lock:
                frame_copy = None if shared["latest_frame"] is None else shared["latest_frame"].copy()

            if frame_copy is None:
                time.sleep(0.02)
                continue

            res = model.predict(source=frame_copy, conf=conf_threshold, device=device, verbose=False)[0]
            fall_conf, boxes = parse_prediction(res)

            fall_window.append(1 if fall_conf >= conf_threshold else 0)
            hits = sum(fall_window)
            is_fall = (hits >= min_fall_frames)

            with lock:
                shared["boxes"] = boxes
                shared["fall_conf"] = fall_conf
                shared["hits"] = hits
                shared["is_fall"] = is_fall
                score_history.append({"Fall Confidence (RT-DETR)": fall_conf})

            # Cap at ~10 detections/sec on fast GPUs so the 8-of-10 window equals ~1.0 second
            elapsed = time.perf_counter() - t0
            if elapsed < 0.10:
                time.sleep(0.10 - elapsed)

    threading.Thread(target=rtdetr_worker, daemon=True).start()

    # Step 4: Smooth 30-FPS display loop (draws latest boxes onto brand-new camera frames)
    last_ui_refresh = 0.0
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                st.warning("Webcam stream ended.")
                break

            with lock:
                shared["latest_frame"] = frame_bgr
                boxes = list(shared["boxes"])
                fall_conf = shared["fall_conf"]
                hits = shared["hits"]
                is_fall = shared["is_fall"]

            status_word = "FALL!" if is_fall else "NO FALL"
            banner = f"Conf: {fall_conf:.2f} | {status_word} ({hits}/10)"
            output_rgb = draw_boxes_and_banner(frame_bgr, boxes, banner, is_fall)
            video_box.image(output_rgb, use_container_width=True)

            # Update chart once every 0.8s so browser stays responsive and lag-free
            now = time.perf_counter()
            if (now - last_ui_refresh) >= 0.80:
                last_ui_refresh = now
                if is_fall:
                    status_box.error(f"LIVE STATUS: FALL DETECTED ({hits}/10 frames)")
                else:
                    status_box.success(f"LIVE STATUS: NO FALL ({hits}/10 frames)")

                metrics_box.markdown(f"**Live Fall Confidence:** `{fall_conf:.2f}` | **Window:** `{hits}/10`")
                if len(score_history) > 1:
                    chart_box.line_chart(pd.DataFrame(list(score_history)), height=240)
    finally:
        shared["running"] = False
        cap.release()


# ==============================================================================
# MAIN APP HEADER & 3 FEATURE TABS
# ==============================================================================
st.title("Elderly Fall Detection System (RT-DETR)")
st.caption("Fine-Tuned RT-DETR-L (`Models/best.pt`) with 8-of-10 Temporal Anti-False-Alarm Window")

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
