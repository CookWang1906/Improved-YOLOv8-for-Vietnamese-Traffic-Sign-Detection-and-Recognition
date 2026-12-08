"""Main entry point for Vietnamese Traffic Sign Detection Streamlit app."""

import sys
import hashlib
import io
import tempfile
import threading
import uuid
from pathlib import Path

# Add project root to path for app imports
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import av
import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer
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

MODES = ["Images (batch)", "Video file", "Take picture", "Camera Realtime"]


class TrafficSignVideoProcessor(VideoProcessorBase):
    """Run YOLO inference on each incoming WebRTC camera frame."""

    def __init__(self, engine):
        self.engine = engine
        self.lock = threading.Lock()

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        image = frame.to_ndarray(format="rgb24")
        with self.lock:
            annotated, result, _ = self.engine.process_video_frame(
                cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            )
        annotated_frame = np.asarray(annotated).copy()
        if not self.engine.has_detection(result):
            cv2.putText(
                annotated_frame,
                "WARNING: NO TRAFFIC SIGN IDENTIFIED (MIN CONFIDENCE 5%)",
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 80, 40),
                2,
                cv2.LINE_AA,
            )
        return av.VideoFrame.from_ndarray(annotated_frame, format="rgb24")


def get_model_manager(default_weights: Path) -> ModelManager:
    """Return a model manager scoped to the current Streamlit user session.

    st.cache_resource is process-wide by default; caching this mutable manager
    there lets one user's model upload/reset affect other users.
    """
    manager_key = "_traffic_sign_model_manager"
    manager = st.session_state.get(manager_key)
    if manager is None or manager.default_weights_path != Path(default_weights):
        manager = ModelManager(default_weights)
        st.session_state[manager_key] = manager
    return manager

def get_session_video_path(suffix: str) -> Path:
    """Return a per-session temporary video path to prevent cross-user collisions."""
    session_id = st.session_state.setdefault("_video_temp_id", uuid.uuid4().hex)
    temp_dir = Path(tempfile.gettempdir())
    path = temp_dir / f"vn_traffic_video_{session_id}{suffix}"
    for stale_path in temp_dir.glob(f"vn_traffic_video_{session_id}.*"):
        if stale_path != path:
            stale_path.unlink(missing_ok=True)
    return path


def clear_session_video_files(reset_id: bool = False) -> None:
    """Remove this session's temporary video files."""
    session_id = st.session_state.get("_video_temp_id")
    if session_id:
        temp_dir = Path(tempfile.gettempdir())
        for video_path in temp_dir.glob(f"vn_traffic_video_{session_id}.*"):
            video_path.unlink(missing_ok=True)
    if reset_id:
        st.session_state.pop("_video_temp_id", None)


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

    st.markdown('<div class="main-header"><h1>🚦 Vietnamese Traffic Sign Detection</h1><p>Mô hình YOLO hỗ trợ nhận dạng biển báo giao thông qua hình ảnh, video và camera thời gian thực</p></div>', unsafe_allow_html=True)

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
    if mode != "Video file":
        clear_session_video_files()
    render_mode_header(mode)

    # ────────── Sidebar: Reset Button (Full Reset - like F5) ──────────
    def do_full_reset():
        AppState.reset_all()
        model_manager.reset()
        clear_session_video_files(reset_id=True)

    render_reset_button(on_click=do_full_reset)

    # ────────── Load Model ──────────
    weights_bytes = AppState.get_weights_bytes()
    if getattr(model_manager, "awaiting_upload", False) and not weights_bytes:
        st.info("Upload a new .pt checkpoint to finish changing the model.")
        st.stop()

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

        run_column, clear_column = st.columns([7, 3])
        with run_column:
            run_clicked = render_run_button(
                "🔍 Chạy phân tích trên tất cả ảnh",
                disabled=not uploaded_files,
            )
        with clear_column:
            render_clear_button(
                "🗑️ Loại bỏ ảnh hiện tại",
                on_click=clear_uploaded_images,
                disabled=not uploaded_files,
            )

        if run_clicked and uploaded_files:
            # Clear current results, shift to previous
            AppState.shift_results()
            AppState.set_processed_images([])

            progress = st.progress(0, text="Đang phân tích ảnh...")
            total_images = len(uploaded_files)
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
                    "unidentified": not engine.has_detection(result),
                })
                AppState.set_processed_images(processed)
                progress.progress(
                    (idx + 1) / total_images,
                    text=f"Đang phân tích ảnh {idx + 1}/{total_images}...",
                )

            progress.empty()
            render_success(f"Đã phân tích xong {len(uploaded_files)} ảnh.")

        # Display image grid
        render_image_grid(AppState.get_processed_images())

    # ────────── MODE: TAKE PICTURE ──────────
    elif mode == "Take picture":
        st.info("Ứng dụng cần quyền truy cập camera để có thể chụp ảnh.")
        allowed = st.checkbox(
            "Đồng ý cho phép ứng dụng truy cập camera",
            key="camera_permission",
        )
        if allowed:
            if st.session_state.get("camera_capture_active", True):
                capture_key = "camera_capture_" + str(st.session_state.get("camera_capture_version", 0))
                captured = st.camera_input("Chụp ảnh", key=capture_key)
            else:
                captured = None
                st.caption("Camera đã tắt sau khi phân tích.")
                if st.button("📷 Chụp thêm ảnh", key="camera_capture_again"):
                    st.session_state["camera_capture_active"] = True
                    st.session_state["camera_capture_version"] += 1
                    st.rerun()

            if captured is not None:
                image_bytes = captured.getvalue()
                digest = hashlib.sha256(image_bytes).hexdigest()
                known = {item["digest"] for item in st.session_state["camera_images"]}
                if digest not in known:
                    st.session_state["camera_images"].append({
                        "digest": digest,
                        "bytes": image_bytes,
                        "name": "camera_" + str(len(st.session_state["camera_images"]) + 1) + ".jpg",
                    })
                    st.session_state["camera_capture_version"] += 1
                    st.rerun()

            camera_images = st.session_state["camera_images"]
            if camera_images:
                st.caption("Đã chụp " + str(len(camera_images)) + " ảnh")
                preview_cols = st.columns(min(3, len(camera_images)))
                for idx, item in enumerate(camera_images):
                    with preview_cols[idx % len(preview_cols)]:
                        st.image(item["bytes"], caption=item["name"], width="stretch")

            run_col, delete_col = st.columns([7, 3])
            with run_col:
                run_camera = st.button(
                    "🔍 Chạy phân tích",
                    type="primary",
                    width="stretch",
                    disabled=not camera_images,
                    key="run_camera_detection",
                )
            with delete_col:
                delete_camera = st.button(
                    "🗑️ Loại bỏ các ảnh hiện tại",
                    width="stretch",
                    disabled=not camera_images,
                    key="delete_camera_photos",
                )

            if delete_camera:
                st.session_state["camera_images"] = []
                st.session_state["camera_capture_version"] += 1
                AppState.set_all_rows([])
                AppState.set_processed_images([])
                st.rerun()

            if run_camera and camera_images:
                AppState.shift_results()
                AppState.set_processed_images([])
                progress = st.progress(0, text="Đang phân tích ảnh...")
                total = len(camera_images)
                rows = []
                for idx, item in enumerate(camera_images, start=1):
                    image = Image.open(io.BytesIO(item["bytes"])).convert("RGB")
                    result, elapsed = engine.run_inference(image)
                    annotated = engine.draw_boxes(image, result)
                    rows.extend(engine.build_result_rows(
                        result, idx, item["name"], elapsed * 1000
                    ))
                    processed = AppState.get_processed_images()
                    processed.append({
                        "idx": idx,
                        "name": item["name"],
                        "original": image,
                        "annotated": annotated,
                        "unidentified": not engine.has_detection(result),
                    })
                    AppState.set_processed_images(processed)
                    progress.progress(idx / total, text="Đang phân tích ảnh " + str(idx) + "/" + str(total) + "...")
                AppState.set_all_rows(rows)
                progress.empty()
                st.session_state["camera_capture_active"] = False
                render_success("Đã phân tích xong " + str(total) + " ảnh từ camera.")
                st.rerun()

        else:
            st.warning("Camera chưa được bật. Vui lòng hãy cấp quyền cho ứng dụng sử dụng camera.")

        render_image_grid(AppState.get_processed_images())

    # ────────── MODE: REALTIME CAMERA ──────────
    elif mode == "Camera Realtime":
        st.info("Ứng dụng cần quyền truy cập camera để có thể phân tích theo thời gian thực.")
        allowed = st.checkbox(
            "Đồng ý cho phép ứng dụng truy cập camera",
            key="realtime_camera_permission",
        )
        if allowed:
            camera_facing = st.radio(
                "Chọn hướng camera",
                ["Camera trước", "Camera sau"],
                horizontal=True,
                key="realtime_camera_facing",
            )
            facing_mode = "user" if camera_facing == "Camera trước" else "environment"
            webrtc_streamer(
                key=f"traffic-sign-realtime-{facing_mode}-{device}-{imgsz}-{conf:.2f}",
                video_processor_factory=lambda: TrafficSignVideoProcessor(engine),
                media_stream_constraints={
                    "video": {"facingMode": {"ideal": facing_mode}},
                    "audio": False,
                },
                async_processing=True,
                rtc_configuration={
                    "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
                },
            )
        else:
            st.warning("Camera đang tắt. Vui lòng bật quyền truy cập để có thể bắt đầu nhận diện thời gian thực.")

    # ────────── MODE: VIDEO ──────────
    elif mode == "Video file":
        video_file = render_video_uploader()

        if video_file:
            video_suffix = Path(video_file.name).suffix.lower()
            if video_suffix not in {".mp4", ".avi", ".mov", ".mkv"}:
                video_suffix = ".mp4"
            video_path = get_session_video_path(video_suffix)
            video_path.write_bytes(video_file.getvalue())

            col1, col2 = st.columns([3, 1])
            with col1:
                render_video_player(str(video_path))
            with col2:
                render_info(
                    "Video đã được thêm vào thành công. "
                    "Vui lòng chọn tần suất lấy khung hình rồi nhấn phân tích."
                )

            # Show the sampling control before the Analyze button so the user
            # can actually configure it for this run.
            sample_every = render_frame_sampler()
            run_video_col, clear_video_col = st.columns([7, 3])
            with run_video_col:
                run_video = render_run_button("▶️ Phân tích Video")
            with clear_video_col:
                clear_video = render_clear_button("🗑️ Loại bỏ Video")

            if clear_video:
                AppState.clear_uploaded_video()
                clear_session_video_files()
                st.rerun()

            if run_video:
                cap = cv2.VideoCapture(str(video_path))
                if not cap.isOpened():
                    cap.release()
                    video_path.unlink(missing_ok=True)
                    render_error("Không thể mở video. Vui lòng thử một file video khác.")
                else:
                    AppState.shift_results()
                    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    frame_placeholder = render_frame_placeholder()
                    progress_bar = render_progress_bar(0, "Đang phân tích video...")
                    frame_idx = 0
                    processed = 0
                    unidentified_frames = []

                    try:
                        while True:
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
                                if not engine.has_detection(result):
                                    unidentified_frames.append(frame_idx)

                                img_idx = processed + 1
                                rows = engine.build_result_rows(
                                    result,
                                    img_idx,
                                    f"frame_{frame_idx}",
                                    elapsed * 1000,
                                )
                                current_rows = AppState.get_all_rows()
                                current_rows.extend(rows)
                                AppState.set_all_rows(current_rows)
                                processed += 1

                            frame_idx += 1
                            progress_value = (
                                min(frame_idx / total_frames, 1.0)
                                if total_frames > 0
                                else 0.0
                            )
                            progress_bar.progress(
                                progress_value,
                                text=(
                                    f"Frame {frame_idx}"
                                    + (f"/{total_frames}" if total_frames > 0 else "")
                                    + f" ({processed} processed)"
                                ),
                            )
                    finally:
                        cap.release()
                        progress_bar.empty()
                        video_path.unlink(missing_ok=True)

                    if processed:
                        render_success(
                            f"Đã phân tích xong {processed} khung hình trong video."
                        )
                    else:
                        render_error("Không đọc được khung hình nào từ video đã chọn.")

                    if unidentified_frames:
                        shown_frames = ", ".join(
                            str(index) for index in unidentified_frames[:10]
                        )
                        remaining = len(unidentified_frames) - 10
                        if remaining > 0:
                            shown_frames += f", ... (+{remaining} khung hình)"
                        st.warning(
                            "⚠️ Không nhận diện được biển báo giao thông ở "
                            f"{len(unidentified_frames)} khung hình "
                            f"(không có dự đoán đạt ngưỡng tin cậy tối thiểu 5%). "
                            f"Khung hình: {shown_frames}."
                        )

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
                "💾 Tải về bảng dạng CSV (Trước)",
                "prev",
            )

    else:
        render_info("Upload media and run detection to see results here.")


if __name__ == "__main__":
    main()