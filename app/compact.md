# Vietnamese Traffic Sign Detection - Streamlit App

## Objective
Build a Streamlit-based inference app for Vietnamese Traffic Sign Detection using YOLOv8, supporting Image batch, Video, and Camera modes with bilingual results tables and persistent model/settings management.

## Key Features Implemented
- **3 Input Modes**: Hình ảnh (batch), Video, Camera
- **52 Traffic Sign Classes**: Loaded from `data/raw-data/classes.txt` (codes) + `classes_vie.txt` (Vietnamese names)
- **Bilingual Display**: Class codes (P124c) on annotated images, full Vietnamese names in results tables
- **Persistent Settings**: Model, device (CPU), imgsz (640/1024), confidence threshold survive mode switches
- **Model Management**: Upload .pt files with validation (magic bytes + YOLO load test), caching, uploader hides after load
- **History**: Two-table history (current + previous run) with CSV download
- **Full Reset**: "Manufacture Reset" button clears ALL session state + model cache (F5 equivalent)

## Architecture (OOP Components)
```
app/
├── main.py                    # Entry point, orchestrates components
├── components/
│   ├── class_names.py         # Lazy loads class codes + Vietnamese names
│   ├── model_loader.py        # ModelManager: upload/validation/caching
│   ├── inference.py           # InferenceEngine: run/draw/build_rows
│   ├── state.py               # AppState: typed session state management
│   └── ui.py                  # Pure rendering functions
```

## Baseline Models
- `runs/detect/baseline_yolov8n/weights/best.pt` (imgsz=640)
- `runs/detect/baseline_yolov8n_1024/weights/best.pt` (imgsz=1024)

## UI Labels (Vietnamese)
| English | Vietnamese |
|---------|------------|
| Images (batch) | Hình ảnh |
| Video file | Video |
| Input Mode | Kiểu dữ liệu đầu vào |
| Model & Inference | Điều chỉnh suy luận mô hình |
| Reset toàn bộ ứng dụng | Manufacture Reset |

## Recent Fixes Applied
1. Table alignment - removed dtype conversion, let Streamlit handle naturally
2. Detection labels - class codes on images, Vietnamese names in table
3. Model uploader hides after load, shows "Thay đổi model" button
3. Progress bar removed from Images mode
4. Full reset clears everything including model
5. All UI labels translated to Vietnamese

## Running the App
```bash
streamlit run app/main.py
# Runs on http://localhost:8507 (or next available port)
```