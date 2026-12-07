"""Main entry point for Vietnamese Traffic Sign Detection Streamlit app."""

import sys
from pathlib import Path

# Add project root to path for app imports
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import hashlib

import cv2
import streamlit as st
import torch
import yaml
from PIL import Image

from app.components.inference import InferenceEngine
from app.components.model_loader import ModelManager
from app.components.state import AppState
from app.components.ui import (
    render_camera_input,
    render_clear_button,
    render_error,
    render_frame_placeholder,
    render_frame_sampler,
    render_image_grid,
    render_image_uploader,
    render_info,
    render_mode_header,
    render_mode_selector,
    render_progress_bar,
    render_reset_button,
    render_results_table,
    render_run_button,
    render_sidebar_settings,
    render_success,
    render_video_player,
    render_video_uploader,
)

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "dataset.yaml"
DEFAULT_WEIGHTS = PROJECT_ROOT / "runs" / "detect" / "baseline_yolov8n" / "weights" / "best.pt"

MODES = ["Images (batch)", "Video file", "Camera (live)"]


@st.cache_resource
def load_class_names(config_path: Path) -> dict[int, str]:
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data.get("names", {})


def main():
    st.set_page_config(
        page_title="VN Traffic Sign Detection",
        page_icon="🚦",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Global CSS (injected once)
    st.markdown("""
    <style>
    .main-header { text-align: center; margin-bottom: 1rem; }
    .mode-badge { display: inline-block; padding: 0.25rem 0.75rem; border-radius: 1rem; background: #e0f2fe; color: #0369a1; font-weight: 600; margin-bottom: 1rem; }
    </style>
    """, unsafe_allow_html=True)

    st.markdown('<div class="main-header"><h1>🚦 Vietnamese Traffic Sign Detection</h1><p>YOLOv8 inference — Image batch • Video • Camera</p></div>', unsafe_allow_html=True)

    # Initialize state
    AppState.init()

    # Model manager
    model_manager = ModelManager(DEFAULT_WEIGHTS)

    # ────────── Sidebar: Model Upload ──────────
    with st.sidebar:
        uploaded_weights = model_manager.render_uploader()

        if uploaded_weights:
            AppState.set_weights_bytes(uploaded_weights)
            AppState.set_weights_hash(hashlib.sha256(uploaded_weights).hexdigest()[:16])
            AppState.set_model_loaded(True)
            st.rerun()

    # ────────── Sidebar: Persistent Settings ──────────
    device_options = ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]
    device, imgsz, conf = render_sidebar_settings(
        device_options,
        AppState.get_device(),
        AppState.get_imgsz(),
        AppState.get_conf(),
    )
    AppState.set_device(device)
    AppState.set_imgsz(imgsz)
    AppState.set_conf(conf)

    # ────────── Sidebar: Mode Selector ──────────
    new_mode = render_mode_selector(MODES, AppState.get_mode())
    if new_mode != AppState.get_mode():
        AppState.set_mode(new_mode)
        # set_mode already handles reset and rerun

    mode = AppState.get_mode()
    render_mode_header(mode)

    # ────────── Sidebar: Reset Button (Full Reset - like F5) ──────────
    def do_full_reset():
        # Clear everything including model
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        model_manager.reset()

    render_reset_button(on_click=do_full_reset)

    # ────────── Load Model ──────────
    weights_bytes = AppState.get_weights_bytes()
    model = model_manager.load_model(weights_bytes, device)

    # Inference engine
    engine = InferenceEngine(model, imgsz, conf, device)

    # ────────── MODE: IMAGES (BATCH) ──────────
    if mode == "Images (batch)":
        uploaded_files = render_image_uploader()

        run_clicked = render_run_button("🔍 Run Detection on All", disabled=not uploaded_files)

        if run_clicked and uploaded_files:
            # Clear current results, shift to previous
            AppState.shift_results()
            AppState.set_processed_images([])

            # Process without progress bar
            for idx, up in enumerate(uploaded_files):
                image = Image.open(up).convert("RGB")
                result, elapsed = engine.run_inference(image)
                annotated = engine.draw_boxes(image, result)

                img_idx = idx + 1
                rows = engine.build_result_rows(result, img_idx, up.name, elapsed * 1000)
                current_rows = AppState.get_all_rows()
                current_rows.extend(rows)
                AppState.set_all_rows(current_rows)

                processed = AppState.get_processed_images()
                processed.append({
                    "idx": img_idx,
                    "name": up.name,
                    "original": image,
                    "annotated": annotated,
                })
                AppState.set_processed_images(processed)

            render_success(f"Processed {len(uploaded_files)} image(s).")

        # Display image grid
        render_image_grid(AppState.get_processed_images())

    # ────────── MODE: VIDEO ──────────
    elif mode == "Video file":
        video_file = render_video_uploader()

        if video_file:
            video_path = Path("temp_video.mp4")
            video_path.write_bytes(video_file.read())

            col1, col2 = st.columns([3, 1])
            with col1:
                render_video_player(str(video_path))
            with col2:
                render_info("Video loaded. Click **Process Video** to run frame-by-frame detection.")

            run_video = render_run_button("▶️ Process Video")
            clear_video = render_clear_button("🗑️ Clear Video")

            if clear_video:
                AppState.shift_results()
                st.rerun()

            if run_video:
                AppState.shift_results()

                cap = cv2.VideoCapture(str(video_path))
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

                sample_every = render_frame_sampler()
                frame_placeholder = render_frame_placeholder()
                progress_bar = render_progress_bar(0, "Processing video...")

                frame_idx = 0
                processed = 0
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break

                    if frame_idx % sample_every == 0:
                        annotated_pil, result, elapsed = engine.process_video_frame(frame)

                        frame_placeholder.image(annotated_pil, caption=f"Frame {frame_idx}", use_container_width=True)

                        img_idx = processed + 1
                        rows = engine.build_result_rows(result, img_idx, f"frame_{frame_idx}", elapsed * 1000)
                        current_rows = AppState.get_all_rows()
                        current_rows.extend(rows)
                        AppState.set_all_rows(current_rows)
                        processed += 1

                    frame_idx += 1
                    render_progress_bar(min(frame_idx / total_frames, 1.0), f"Frame {frame_idx}/{total_frames} ({processed} processed)")

                cap.release()
                progress_bar.empty()
                render_success(f"Processed {processed} frames from video.")

    # ────────── MODE: CAMERA ──────────
    elif mode == "Camera (live)":
        render_info("Camera mode uses your browser's webcam. Take a snapshot to run detection.")

        cam_image = render_camera_input()

        if cam_image:
            # Shift previous results before new detection
            AppState.shift_results()

            image = Image.open(cam_image).convert("RGB")
            result, elapsed = engine.run_inference(image)
            annotated = engine.draw_boxes(image, result)

            c1, c2 = st.columns(2)
            with c1:
                st.image(image, caption="Khung hình", use_container_width=True)
            with c2:
                st.image(annotated, caption="Dự đoán", use_container_width=True)

            img_idx = 1
            rows = engine.build_result_rows(result, img_idx, "camera_snapshot", elapsed * 1000)
            AppState.set_all_rows(rows)

    # ────────── RESULTS TABLES ──────────
    prev_rows = AppState.get_prev_rows()
    current_rows = AppState.get_all_rows()

    if prev_rows or current_rows:
        st.divider()

        # Current results table
        if current_rows:
            render_results_table(current_rows, "📋 Bảng dự đoán kết quả", "💾 Download CSV", "current")

        # Previous results table (older run)
        if prev_rows:
            render_results_table(
                prev_rows,
                "📋 Bảng dự đoán kết quả (Trước)",
                "💾 Download CSV (Trước)",
                "prev",
            )

    else:
        render_info("Upload media and run detection to see results here.")


if __name__ == "__main__":
    main()