# Tasks va checklist du an

Cap nhat tu audit ma nguon va ket qua thuc nghiem hien tai.

## Trang thai tong quan

- [x] Kiem tra cau truc du lieu va EDA
- [x] Xay dung va test module tien xu ly/phan chia du lieu
- [x] Tao dataset train/val/test va config YAML
- [x] Huấn luyện YOLOv8n baseline 640
- [x] Huấn luyện YOLOv8n 1024
- [x] Danh gia 640 va 1024 tren 477 anh test
- [ ] Xay dung P2 Head
- [ ] Ablation study
- [ ] Thí nghiệm robust/OOD
- [ ] Hoan thien Streamlit
- [ ] Tong hop bao cao cuoi

## P0 - Loi cau truc va suc khoe repository

- [x] Hoan thien `app/main.py`; hien tai file rong, README goc chua Streamlit hoat dong.
- [x] Them phan kiem tra khoi tao ung dung va fallback khi khong tim thay checkpoint.
- [x] Them CLI hoac ham main cho `src/data_preparation.py`; hien tai chi cung cap cac ham va khong thuc thi duoc mot lan tu terminal.
- [ ] Dong bo script training voi dataset config; kiem tra duong dan tuyet doi/tuong doi va viet ra manifest run.
- [x] Bo `assignments` khong su dung trong `assign_splits()` neu khong can thiet; giu hoac khai thac o report.
- [ ] Xac minh tinh nhat quan cua luong EDA va tien xu ly:
  - [ ] 3,216 matched stems
  - [ ] 25 empty labels
  - [ ] 52 lop va tong 8,334 bounding box
  - [ ] count train/val/test sau khi loai bo va nhom gan trung
- [ ] Them lock/seed cho tat ca random crop, split, augmentation va dataloader.
- [ ] Xac nhan file nang, dataset va output khong bi ban accidental vao Git.

## P1 - Test va kiem chung can lam

- [x] Chay 8 unit test data preparation hien co; tat ca deu pass.
- [ ] Chay test tren nhiu duong thuoc du lieu va check encoding Unicode.
- [ ] Test retry/timeout va loi mang trong `test_baseline_model.py`.
- [ ] Cai lai test baseline de khong tai/xoa `yolov8n.pt` mot cach ngam dinh trong repository.
- [ ] Kiem tra test script baseline khi GPU va CPU co san.
- [ ] Them test validate config YAML: duong dan, class IDs lien tuc, train/val/test khong rong.
- [ ] Them test cho file anh hu hong, label rong, class ID ngoai mien, nhieu nhan/anh cung stem.
- [ ] Them test khoi tao P2/ablation va shape tensor dau ra.
- [ ] Them test smoke Streamlit bang du lieu nho.
- [ ] Them CI command: compile, unittest, model dry-run, Streamlit startup.
- [ ] Doc va luu ket qua test vao `results/tables/`.

## P1 - Code/tho moi can bo sung

- [ ] Tach cau hinh experiment thanh YAML/dataclass thay vi tham so hard-code.
- [ ] Bo sung CLI chung cho:
  - [ ] `prepare`
  - [ ] `train`
  - [ ] `eval`
  - [ ] `predict`
- [ ] Ghi run manifest gom:
  - [ ] commit hash
  - [ ] dataset hash
  - [ ] seed
  - [ ] environment/package versions
  - [ ] hyperparameters
  - [ ] checkpoint path
- [ ] Them tien ich tinh model size, FLOPs, parameters, latency, FPS va peak VRAM/RAM.
- [ ] Them metric theo lop va bieu do confusion matrix/PR curves cho moi run.
- [ ] Them bao cao nhom vat the nho theo nguong dien tich piksel (vi du <32x32).
- [ ] Them test strong OOD: blur, noise, brightness, low resolution, occlusion.

## P1 - P2 Head va ablation

- [ ] Nghien cuu va xay dung P2 head compat voi Ultralytics YOLOv8n.
- [ ] Save/checkpoint co san cho P2 run.
- [ ] Chay baseline 640 dau cua cung data/seed.
- [ ] Chay baseline 1024 dau cua cung data/seed.
- [ ] Chay P2 Head voi imgsz 1024.
- [ ] Chay P2 + Blur Augmentation.
- [ ] Chay P2 + Wise-IoU.
- [ ] Chay Full: P2 + Blur + Wise-IoU.
- [ ] Uu tien ca mAP va recall lop hiem, khong chi mAP trung binh.
- [ ] Toi thieu 3 seed moi cau hinh neu tai nguyen cho phep.
- [ ] Chay benchmark co dieu kien giong nhau; ghi batch size, device, imgsz va warm-up.

## P2 - Tang cuong tham so va du lieu

- [ ] Kiem tra phan phoi lop va class imbalance.
- [ ] Xay bo sung du lieu cho cac lop it mau: P.117*, B.8a, cac lop chi co 1-5 object trong test.
- [ ] Bo sung pre/post augmentation co kiem soat, tranh tao anh bi nhieu/artifact.
- [ ] Xay dung tap OOD rieng va khong reuse test hoac val.
- [ ] Kiem tra leakage theo phu gan trung va hash anh.
- [ ] Danh gia theo kich thuoc bbox va khoang cach camera.
- [ ] So sanh ket qua 640/1024 voi confidence interval hoac repeated runs.

## P2 - Streamlit va demo

- [x] Xay giao dien Image Inference.
- [x] Cho phep upload va chon checkpoint `.pt`.
- [x] Hien thi confidence, class name, bounding box va thoi gian xu ly.
- [ ] Xay Video Inference voi frame sampling va FPS.
- [0] Xay Webcam Inference neu moi truong browser ho tro. (deleted)
- [x] Chon device CPU/CUDA va cap confidence threshold.
- [x] Xu ly file loi, model file loi, anh/video khong doc duoc.
- [x] Test startup bang `streamlit run app/main.py`.
- [ ] Viet huong dan cai model moi va demo tren Kaggle/Streamlit Cloud neu can.

## P2 - Bao cao va tai lieu

- [ ] Hoan thien bang ket qua baseline 640/1024; da co so lieu dau.
- [ ] Bo sung bang so lieu P2/ablation sau khi co run that.
- [ ] Bo sung plots: train/val loss, mAP, PR, confusion matrix, latency-accuracy.
- [ ] Ghi ro cac lop thieu hieu nang va han che cua tap du lieu.
- [ ] Dong bo README, guide, notebook va report neu cài dat hoac config thay doi.
- [ ] Phan tach ket qua du lieu, huấn luyện va eval de co the tai lap.
- [ ] Chuan bi appendix: hyperparameters, environment, seed va cac lenh run.

## Checklist kiem tra truoc khi nop

- [ ] Mo repo tren may moi va chay duoc du kien setup.
- [ ] Tat ca duong dan trong README, guide va notebook hop le tren Windows.
- [ ] Khong con `TODO`, placeholder hoac nhac den kenh chua co.
- [ ] Test data preparation pass.
- [ ] Compileall pass.
- [ ] Checkpoint final duoc ghi ro nguon va kich thuoc.
- [ ] Dataset, config, label map va ma so lop khop 100%.
- [ ] Ket qua P2 va ablation duoc xac nhan bang log/run khong thay the bang gia tri mong doi.
- [ ] README va tasks cap nhat sau moi thí nghiệm.