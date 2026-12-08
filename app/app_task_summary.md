# App Task Summary - Vietnamese Traffic Sign Detection Streamlit App

## Task Overview
Build a complete Streamlit inference application for Vietnamese Traffic Sign Detection using YOLOv8, with support for batch images, video files, and live camera input. The app must display bilingual results (class codes on annotated images, Vietnamese names in tables) and provide persistent model/settings management.

## Requirements Delivered

### 1. Core Functionality
- **Image Batch Mode**: Upload multiple images, run detection on all, display original vs annotated grid
- **Video Mode**: Upload video, frame-by-frame processing with configurable sampling, live frame preview
- **Camera Mode**: Browser webcam snapshot, single-frame detection with history shifting

### 2. Class Names & Bilingual Display
- 52 traffic sign classes from `data/raw-data/classes.txt` (class codes: P124c, W32a, etc.)
- Vietnamese names from `data/raw-data/classes_vie.txt` (e.g., "Cấm xe tải", "Giao cắt có đèn hiệu")
- **Annotated images**: Show class code (short, readable on bounding boxes)
- **Results tables**: Show full Vietnamese name (descriptive for users)
- Lazy loading with fallback to config YAML

### 3. Model Management
- Default: `runs/detect/baseline_yolov8n/weights/best.pt`
- File upload with validation:
  - Magic bytes check (PyTorch zip format)
  - YOLO load test (catches corrupt/incompatible files)
- Caching via `@st.cache_resource` (keyed by weights hash + device)
- Uploader hides after successful load, shows "Thay đổi model" button

### 4. Persistent Settings (Survive Mode Switch)
- Device: CPU only (no CUDA for demo)
- Inference size: 640 / 1024
- Confidence threshold: 0.0 - 1.0 slider
- Model selection persists across modes

### 5. Results & History
- Two-table history: Current run + Previous run (shifted on new detection)
- Columns: ID, Ảnh, Tên biển báo, Độ tin cậy (%), Khung giới hạn, Thời gian suy luận (ms)
- CSV download per table
- Table alignment: all centered except "Tên biển báo" (left-aligned)

### 6. UI/UX Polish
- All labels in Vietnamese
- Mode selector: Hình ảnh / Video / Camera
- Settings header: "⚙️ Điều chỉnh suy luận mô hình"
- Reset button: "🔄 Manufacture Reset" (full F5-style reset)
- No progress bar in Images mode (per user request)
- Clean, responsive layout

### 7. Full Reset Capability
- "Manufacture Reset" button clears:
  - ALL session state keys
  - Model cache (ModelManager.reset())
  - Equivalent to browser refresh (F5)

## Architecture

### Component Structure
```
app/
├── main.py                     # ~280 lines - orchestrates everything
├── components/
│   ├── __init__.py
│   ├── class_names.py          # ClassNamesLoader - lazy load codes + Vietnamese names
│   ├── model_loader.py         # ModelManager - upload, validate, cache, load
│   ├── inference.py            # InferenceEngine - run_inference, draw_boxes, build_result_rows, process_video_frame
│   ├── state.py                # AppState - typed session state with shift_results()
│   └── ui.py                   # Pure render functions (no logic)
```

### Key Classes

**ClassNamesLoader** (`class_names.py`)
- `get_class_code(idx)` → "P124c" (for bounding boxes)
- `get_class_name_vie(idx)` → "Cấm xe tải" (for tables)
- Loads from data files, falls back to dataset.yaml

**ModelManager** (`model_loader.py`)
- `render_uploader()` → shows uploader OR success+change button
- `load_model(weights_bytes, device)` → cached YOLO model
- `validate_weights(bytes)` → magic bytes + YOLO test
- `reset()` → clears cache

**InferenceEngine** (`inference.py`)
- `run_inference(pil_image)` → (result, elapsed_seconds)
- `draw_boxes(pil_image, result)` → annotated PIL image (uses class codes)
- `build_result_rows(result, img_idx, img_name, elapsed_ms)` → list[dict] (uses Vietnamese names)
- `process_video_frame(cv2_frame)` → (annotated_pil, result, elapsed)

**AppState** (`state.py`)
- Typed getters/setters for all session state keys
- `shift_results()` → current → previous, clear current (max 2 tables)
- `reset_results(keep_model)` → clear results, optionally keep model
- `init()` → initialize defaults

## Files Modified/Created

### New Files
- `app/components/__init__.py`
- `app/components/class_names.py`
- `app/components/model_loader.py`
- `app/components/inference.py`
- `app/components/state.py`
- `app/components/ui.py`
- `app/main.py` (refactored from monolithic)
- `compact.md` (this summary)
- `app_task_summary.md` (this file)

### Configuration
- `configs/dataset.yaml` - 52 class names (used as fallback)
- `data/raw-data/classes.txt` - class codes (52 lines)
- `data/raw-data/classes_vie.txt` - Vietnamese names (52 lines)

### Model Weights (Pre-existing)
- `runs/detect/baseline_yolov8n/weights/best.pt` (640)
- `runs/detect/baseline_yolov8n_1024/weights/best.pt` (1024)

## Running the App
```bash
cd D:\Programming\.vscode\Coding\Data Science\Improved-YOLOv8-for-Vietnamese-Traffic-Sign-Detection-and-Recognition
streamlit run app/main.py
# Opens at http://localhost:8507 (or next available port)
```

## Testing Checklist
- [x] Model upload validates .pt files, rejects invalid files
- [x] Uploader hides after load, "Thay đổi model" appears
- [x] Mode switch: Hình ảnh ↔ Video ↔ Camera preserves model/device/imgsz/conf
- [x] Images mode: batch upload, grid display, no progress bar
- [x] Video mode: frame sampling, live preview, CSV download
- [x] Camera mode: snapshot, history shifts (previous → older, current → previous)
- [x] Tables: Vietnamese names, centered alignment, left-align "Tên biển báo"
- [x] Annotated images: class codes (P124c) on bounding boxes
- [x] Manufacture Reset: clears everything, back to initial state
- [x] CPU-only inference works (no CUDA required)

## Known Limitations
- CPU only (no GPU acceleration in demo)
- Video processing is sequential (not parallelized)
- Camera mode uses browser webcam API (requires HTTPS or localhost)
- Max 2 history tables (current + previous)
- No real-time video streaming (frame-by-frame only)