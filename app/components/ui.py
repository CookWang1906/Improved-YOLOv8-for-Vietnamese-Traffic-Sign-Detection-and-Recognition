"""UI components for rendering tables and media."""

import pandas as pd
import streamlit as st


def render_results_table(rows: list[dict], title: str, download_label: str, key_prefix: str):
    """Render a results table with fixed columns and center alignment."""
    if not rows:
        return

    st.subheader(title)

    df = pd.DataFrame(rows)

    # Column order
    display_cols = [
        "ID", "Ảnh", "Tên biển báo", "Độ tin cậy (%)", "Khung giới hạn", "Thời gian suy luận (ms)"
    ]
    existing_cols = [c for c in display_cols if c in df.columns]
    df = df[existing_cols]

    styled_df = df.style.set_properties(
        **{"text-align": "center", "vertical-align": "middle"}
    ).set_table_styles(
        [
            {
                "selector": "th",
                "props": [
                    ("text-align", "center"),
                    ("vertical-align", "middle"),
                ],
            }
        ]
    )
    st.dataframe(
        styled_df,
        use_container_width=True,
        hide_index=True,
        key=f"{key_prefix}_table",
    )

    # Download button
    csv = df[existing_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        download_label,
        csv,
        file_name=f"detections_{key_prefix}_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
        use_container_width=True,
        key=f"{key_prefix}_download",
    )


def render_image_grid(processed_images: list[dict]):
    """Render original vs annotated images in a 2-column grid."""
    if not processed_images:
        return

    st.subheader("📸 Kết quả — Ảnh gốc vs Dự đoán của mô hình")

    for i in range(0, len(processed_images), 2):
        cols = st.columns(2)
        for j, col in enumerate(cols):
            if i + j < len(processed_images):
                item = processed_images[i + j]
                with col:
                    st.markdown(f"**#{item['idx']} — {item['name']}**")
                    c1, c2 = st.columns(2)
                    with c1:
                        st.image(item["original"], caption="Ảnh gốc", use_container_width=True)
                    with c2:
                        st.image(item["annotated"], caption="Dự đoán", use_container_width=True)


def render_video_player(video_path: str):
    """Render video player."""
    st.video(video_path)


def render_camera_input() -> bytes | None:
    """Render camera input widget."""
    return st.camera_input("Webcam", key="webcam")


def render_sidebar_settings(device_options: list[str], current_device: str, current_imgsz: int, current_conf: float) -> tuple[str, int, float]:
    """Render sidebar settings, return updated values."""
    st.sidebar.header("⚙️ Inference settings")

    device = st.sidebar.radio(
        "Device",
        options=device_options,
        index=device_options.index(current_device) if current_device in device_options else 0,
        key="device_select",
        horizontal=True,
    )

    imgsz = st.sidebar.radio(
        "Inference size (imgsz)",
        [640, 1024],
        index=[640, 1024].index(current_imgsz),
        key="imgsz_select",
        horizontal=True,
    )

    conf = st.sidebar.slider(
        "Confidence threshold",
        0.0, 1.0, current_conf, 0.05,
        key="conf_select",
    )

    return device, imgsz, conf


def render_mode_selector(modes: list[str], current_mode: str) -> str:
    """Render mode selector in sidebar."""
    st.sidebar.divider()
    st.sidebar.header("📥 Input type")

    mode_labels = {
        "Images (batch)": "Hình ảnh",
        "Video file": "Video",
        "Camera (live)": "Camera",
    }
    display_modes = [mode_labels.get(m, m) for m in modes]
    current_display = mode_labels.get(current_mode, current_mode)

    new_display = st.sidebar.radio(
        "Input type",
        display_modes,
        index=display_modes.index(current_display) if current_display in display_modes else 0,
        key="mode_radio",
        label_visibility="collapsed",
    )

    # Map back to internal mode
    reverse_map = {v: k for k, v in mode_labels.items()}
    return reverse_map.get(new_display, modes[0])


def render_reset_button(on_click=None):
    """Render global reset button."""
    st.sidebar.divider()
    if st.sidebar.button("🔄 Manufacture Reset", type="secondary", use_container_width=True, on_click=on_click):
        st.rerun()


def render_mode_header(mode: str):
    """Render mode-specific header."""
    headers = {
        "Images (batch)": "🖼️ Chế độ: Hình ảnh",
        "Video file": "🎥 Chế độ: Video",
        "Camera (live)": "📷 Chế độ: Camera",
    }
    st.markdown(f"### {headers.get(mode, mode)}")


def render_image_uploader() -> list:
    """Render multi-image uploader."""
    return st.file_uploader(
        "Upload images",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        accept_multiple_files=True,
        key="image_uploader",
    )


def render_video_uploader() -> bytes | None:
    """Render video uploader."""
    return st.file_uploader("Upload video", type=["mp4", "avi", "mov", "mkv"], key="video_uploader")


def render_run_button(label: str, disabled: bool = False) -> bool:
    """Render primary run button."""
    return st.button(label, type="primary", use_container_width=True, disabled=disabled)


def render_clear_button(label: str) -> bool:
    """Render clear button."""
    return st.button(label, use_container_width=True)


def render_frame_sampler() -> int:
    """Render frame sampling slider for video."""
    return st.slider("Process every N frames", 1, 30, 5, key="video_sample")


def render_progress_bar(progress: float, text: str):
    """Render progress bar."""
    return st.progress(progress, text=text)


def render_success(message: str):
    """Render success message."""
    st.success(message)


def render_error(message: str):
    """Render error message."""
    st.error(message)


def render_info(message: str):
    """Render info message."""
    st.info(message)


def render_frame_placeholder():
    """Create empty placeholder for frame updates."""
    return st.empty()


def render_spinner(text: str):
    """Context manager for spinner."""
    return st.spinner(text)