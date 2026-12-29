# Model Weights Directory

Place trained `.pt` weights here for automatic discovery by `backend/app/detectors/alcohol.py`:

1. `alcohol_yolo11n.pt` (preferred custom-trained alcohol container model)
   - Produced by `python ml/training/train_yolo_alcohol.py --model yolo11n.pt`
2. `yolo11n.pt` (optional COCO pretrained fallback weights for generic `bottle`, `wine glass`, `cup`)
   - Auto-downloaded by Ultralytics when running `YOLO("yolo11n.pt")` with internet access.
3. `drowsiness_eye_cnn.pth` (optional PyTorch CNN eye-state classifier checkpoint)
   - Produced by `python ml/training/train_drowsiness_cnn.py`

Until weights are placed in this directory and `ultralytics` is installed, the backend honestly
reports `yolo_status = "weights_missing"` or `"ultralytics_not_installed"` and runs behavioral
sway analysis without emitting fake bounding boxes.
