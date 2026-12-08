"""UI components for rendering tables and media."""

import pandas as pd
import streamlit as st


def render_results_table(
    rows: list[dict],
    title: str,
    download_label: str,
    key_prefix: str
):
    """Render a responsive results table with centered cell content."""

    if not rows:
        return

    st.subheader(title)

    df = pd.DataFrame(rows)

    # Define column order
    display_cols = [
        "ID",
        "Ảnh",
        "Tên biển báo",
        "Độ tin cậy (%)",
        "Khung giới hạn",
        "Thời gian suy luận (ms)"
    ]

    existing_cols = [c for c in display_cols if c in df.columns]
    df = df[existing_cols]

    # Use a responsive HTML table instead of st.dataframe.
    # st.html ensures CSS is interpreted as HTML/CSS instead of Markdown text.
    width_percentages = {
        "ID": 8,
        "Ảnh": 15,
        "Tên biển báo": 22,
        "Độ tin cậy (%)": 13,
        "Khung giới hạn": 25,
        "Thời gian suy luận (ms)": 17,
    }

    column_width_rules = []
    for index, column in enumerate(existing_cols, start=1):
        width = width_percentages.get(column)
        if width is not None:
            column_width_rules.append(
                f".results-table th:nth-child({index}), "
                f".results-table td:nth-child({index}) {{ width: {width}%; }}"
            )

    alignment_rules = []
    for column, alignment in (
        ("Tên biển báo", "left"),
        ("Thời gian suy luận (ms)", "right"),
    ):
        if column in existing_cols:
            index = existing_cols.index(column) + 1
            alignment_rules.append(
                f".results-table tbody td:nth-child({index}) "
                f"{{ text-align: {alignment}; }}"
            )

    table_html = df.to_html(
        index=False,
        escape=True,
        border=0,
        classes="results-table",
        float_format=lambda value: f"{value:.1f}",
    )

    responsive_css = """
    <style>
    .results-table-wrap {
        width: 100%;
        max-width: 100%;
        overflow: hidden;
    }
    .results-table {
        width: 100%;
        max-width: 100%;
        table-layout: fixed;
        border-collapse: collapse;
        color: var(--text-color);
        margin: 0;
    }
    .results-table th,
    .results-table td {
        box-sizing: border-box;
        padding: 0.5rem 0.4rem;
        border-bottom: 1px solid rgba(128, 128, 128, 0.25);
        text-align: center;
        vertical-align: middle;
        white-space: normal;
        overflow-wrap: anywhere;
        word-break: break-word;
        font-size: clamp(0.68rem, 1.5vw, 0.88rem);
        line-height: 1.35;
    }
    .results-table th {
        background: var(--secondary-background-color);
        font-weight: 600;
    }
    .results-table thead th {
        height: 3.5rem;
        padding: 0.65rem 0.4rem;
        text-align: center !important;
        vertical-align: middle !important;
    }
    @media (max-width: 640px) {
        .results-table th,
        .results-table td {
            padding: 0.3rem 0.2rem;
            font-size: 0.68rem;
            line-height: 1.25;
        }
    }
    </style>
    """

    responsive_rules = "\n".join(column_width_rules + alignment_rules)
    table_component = (
        responsive_css
        + f"<style>{responsive_rules}</style>"
        + f'<div class="results-table-wrap">{table_html}</div>'
    )
    st.html(table_component, width="stretch")

    # Download CSV
    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        download_label,
        csv,
        file_name=(
            f"detections_{key_prefix}_"
            f"{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv"
        ),
        mime="text/csv",
        width="stretch",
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
                        st.image(item["original"], caption="Ảnh gốc", width="stretch")
                    with c2:
                        st.image(item["annotated"], caption="Dự đoán", width="stretch")

def render_video_player(video_path: str):
    """Render video player."""
    st.video(video_path)

def render_device_selector(current_device: str, cuda_available: bool) -> str:
    """Render device selector with CPU and CUDA/GPU options using buttons."""
    st.sidebar.markdown("**Cấu hình**")

    col1, col2 = st.sidebar.columns(2)

    def select_cpu():
        st.session_state["device"] = "cpu"

    def select_cuda():
        st.session_state["device"] = "cuda:0"

    # CPU button (always available)
    cpu_label = "✅ cpu" if current_device == "cpu" else "💻 cpu"
    col1.button(
        cpu_label,
        width="stretch",
        key="device_cpu",
        on_click=select_cpu,
    )

    # CUDA/GPU button
    gpu_label = "✅ gpu" if current_device.startswith("cuda") else "🚀 gpu"
    gpu_disabled = not cuda_available or current_device.startswith("cuda")
    col2.button(
        gpu_label,
        width="stretch",
        key="device_gpu",
        disabled=gpu_disabled,
        on_click=select_cuda,
    )

    # Show lock icon and tooltip if CUDA not available
    if not cuda_available:
        st.sidebar.caption("🔒 CUDA/GPU is not available!")

    return st.session_state.get("device", current_device)

def render_sidebar_settings(
    device_options: str | list[str],
    current_device: str | int,
    current_imgsz: int | float,
    current_conf: float | bool,
    cuda_available: bool | None = None,
) -> tuple[str, int, float]:
    """Render sidebar settings, with backward-compatible argument support."""
    if isinstance(device_options, list):
        options = device_options
        resolved_device = str(current_device)
        resolved_imgsz = int(current_imgsz)
        resolved_conf = float(current_conf)
        resolved_cuda = "cuda:0" in options if cuda_available is None else bool(cuda_available)
    else:
        resolved_device = str(device_options)
        resolved_imgsz = int(current_device)
        resolved_conf = float(current_imgsz)
        resolved_cuda = bool(current_conf)

    st.sidebar.header("⚙️ Inference Settings")

    device = render_device_selector(resolved_device, resolved_cuda)

    imgsz = st.sidebar.radio(
        "Kích thước ảnh đầu vào",
        [640, 1024],
        index=[640, 1024].index(resolved_imgsz),
        key="imgsz_select",
        horizontal=True,
    )

    conf = st.sidebar.slider(
        "Ngưỡng độ tin cậy",
        0.0, 1.0, resolved_conf, 0.05,
        key="conf_select",
    )

    return device, imgsz, conf

def render_mode_selector(modes: list[str], current_mode: str) -> str:
    """Render mode selector in sidebar."""
    st.sidebar.divider()
    st.sidebar.header("📥 Input Type")

    mode_labels = {
        "Images (batch)": "Hình ảnh",
        "Video file": "Video",
        "Take picture": "Chụp ảnh",
        "Camera Realtime": "Camera Realtime",
    }
    display_modes = [mode_labels.get(m, m) for m in modes]
    current_display = mode_labels.get(current_mode, current_mode)

    # Keep the widget value equal to the internal mode key. format_func
    # changes only the displayed label, so reset state can use KEY_MODE directly.
    return st.sidebar.radio(
        "Input Type",
        modes,
        index=modes.index(current_mode) if current_mode in modes else 0,
        format_func=lambda mode: mode_labels.get(mode, mode),
        key="mode_radio",
        label_visibility="collapsed",
    )

def render_reset_button(on_click=None):
    """Render global reset button."""
    st.sidebar.divider()
    st.sidebar.button(
        "🔄 Manufacture Reset",
        type="secondary",
        width="stretch",
        on_click=on_click,
        key="manufacture_reset",
    )

def render_mode_header(mode: str):
    """Render the selected input-mode heading with a matching inline SVG icon."""
    headers = {
        "Images (batch)": "Input type: Hình ảnh",
        "Video file": "Input type: Video",
        "Take picture": "Input type: Chụp ảnh",
        "Camera Realtime": "Input type: Camera Realtime",
    }
    icons = {
        "Images (batch)": """
            <svg viewBox="0 0 24 24" aria-hidden="true">
                <rect x="3" y="3" width="18" height="18" rx="2"
                      fill="none" stroke="currentColor" stroke-width="1.8"/>
                <circle cx="8.5" cy="8.5" r="1.6" fill="none"
                        stroke="currentColor" stroke-width="1.6"/>
                <path d="m21 15-5-5L5 21" fill="none"
                      stroke="currentColor" stroke-width="1.8"
                      stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
        """,
        "Video file": """
            <svg viewBox="0 0 24 24" aria-hidden="true">
                <rect x="3" y="5" width="13" height="14" rx="2"
                      fill="none" stroke="currentColor" stroke-width="1.8"/>
                <path d="m16 10 5-3v10l-5-3z" fill="none"
                      stroke="currentColor" stroke-width="1.8"
                      stroke-linejoin="round"/>
            </svg>
        """,
        "Take picture": """
            <svg viewBox="0 0 24 24" aria-hidden="true">
                <path d="M4 7h3l1.5-2h7L17 7h3a1 1 0 0 1 1 1v10a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V8a1 1 0 0 1 1-1Z"
                      fill="none" stroke="currentColor" stroke-width="1.8"
                      stroke-linejoin="round"/>
                <circle cx="12" cy="13" r="3.4" fill="none"
                        stroke="currentColor" stroke-width="1.8"/>
            </svg>
        """,
        "Camera Realtime": """
            <svg viewBox="0 0 24 24" aria-hidden="true">
                <rect x="3" y="6" width="13" height="12" rx="2"
                      fill="none" stroke="currentColor" stroke-width="1.8"/>
                <path d="m16 10 5-3v10l-5-3z" fill="none"
                      stroke="currentColor" stroke-width="1.8"
                      stroke-linejoin="round"/>
                <circle cx="7" cy="9.5" r="1" fill="currentColor"/>
            </svg>
        """,
    }
    icon = icons.get(mode, icons["Images (batch)"])
    label = headers.get(mode, mode)

    st.html(
        f"""
        <div style="display:flex;align-items:center;gap:0.65rem;
                    margin:0.25rem 0 1rem 0;color:var(--text-color);">
            <span style="display:inline-flex;width:1.7rem;height:1.7rem;
                         flex:0 0 1.7rem;align-items:center;justify-content:center;">
                {icon}
            </span>
            <h3 style="margin:0;font-size:1.35rem;font-weight:650;line-height:1.3;">
                {label}
            </h3>
        </div>
        <style>
            svg { width:100%; height:100%; }
        </style>
        """,
        width="stretch",
    )

def render_image_uploader() -> list:
    """Render multi-image uploader."""
    upload_version = st.session_state.get("image_upload_version", 0)
    return st.file_uploader(
        "Upload images",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        accept_multiple_files=True,
        key=f"image_uploader_{upload_version}",
    )

def render_video_uploader() -> bytes | None:
    """Render video uploader."""
    upload_version = st.session_state.get("video_upload_version", 0)
    return st.file_uploader(
        "Upload video",
        type=["mp4", "avi", "mov", "mkv"],
        key=f"video_uploader_{upload_version}",
    )

def render_run_button(label: str, disabled: bool = False) -> bool:
    """Render primary run button."""
    return st.button(label, type="primary", width="stretch", disabled=disabled)

def render_clear_button(
    label: str,
    on_click=None,
    disabled: bool = False,
) -> bool:
    """Render clear button."""
    return st.button(
        label,
        width="stretch",
        on_click=on_click,
        disabled=disabled,
    )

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