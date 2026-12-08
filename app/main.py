"""Main entry point for Vietnamese Traffic Sign Detection Streamlit app."""

import sys
from pathlib import Path

# Add project root to path for app imports
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import streamlit as st
import torch
from PIL import Image

from app.components.inference import InferenceEngine
from app.components.model_loader import ModelManager
from app.components.state import AppState
from app.components.ui import (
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

DEFAULT_WEIGHTS = PROJECT_ROOT / "runs" / "detect" / "baseline_yolov8n" / "weights" / "best.pt"

MODES = ["Images (batch)", "Video file"]


@st.cache_resource
def get_model_manager(default_weights: Path) -> ModelManager:
    return ModelManager(default_weights)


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

    st.markdown('<div class="main-header"><h1>🚦 Vietnamese Traffic Sign Detection</h1><p>YOLOv8 inference — Image batch • Video</p></div>', unsafe_allow_html=True)

    # Initialize state
    AppState.init()

    model_manager = get_model_manager(DEFAULT_WEIGHTS)

    # ────────── Sidebar: Model Upload ──────────
    with st.sidebar:
        uploaded_weights = model_manager.render_uploader()

        if uploaded_weights:
            AppState.set_weights_bytes(uploaded_weights)

    # ────────── Sidebar: Persistent Settings ──────────
    cuda_available = torch.cuda.is_available()
    device, imgsz, conf = render_sidebar_settings(
        AppState.get_device(),
        AppState.get_imgsz(),
        AppState.get_conf(),
        cuda_available,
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
        AppState.reset_all()
        model_manager.reset()
        Path("temp_video.mp4").unlink(missing_ok=True)

    render_reset_button(on_click=do_full_reset)

    # ────────── Load Model ──────────
    weights_bytes = AppState.get_weights_bytes()
    try:
        model = model_manager.load_model(weights_bytes, device)
    except (FileNotFoundError, RuntimeError, OSError) as exc:
        render_error(str(exc))
        if model_manager.default_weights_path.is_file():
            st.info("Upload a valid `.pt` checkpoint in the sidebar to continue.")
        else:
            st.info(
                "No baseline checkpoint was found. Add `runs/detect/baseline_yolov8n/weights/best.pt` "
                "or upload a `.pt` checkpoint."
            )
        st.stop()

    # Inference engine
    engine = InferenceEngine(model, imgsz, conf, device)

    # ────────── MODE: IMAGES (BATCH) ──────────
    if mode == "Images (batch)":
        uploaded_files = render_image_uploader()

        def clear_uploaded_images():
            AppState.clear_uploaded_images()

        run_column, clear_column = st.columns(2)
        with run_column:
            run_clicked = render_run_button(
                "🔍 Run Detection on All",
                disabled=not uploaded_files,
            )
        with clear_column:
            render_clear_button(
                "🗑️ Clear Images",
                on_click=clear_uploaded_images,
                disabled=not uploaded_files,
            )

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

                        frame_placeholder.image(
                            annotated_pil,
                            caption=f"Frame {frame_idx}",
                            width="stretch",
                        )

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
                # Clean up temp video file
                video_path.unlink(missing_ok=True)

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