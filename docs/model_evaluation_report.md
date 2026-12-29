# Model Evaluation Report

> **Transparency Notice:** No fabricated benchmark numbers are pre-filled in this document.
> Run the reproducible scripts under `ml/training/` and `ml/evaluation/` to populate real
> measured results on your hardware and downloaded datasets.

## 1. Local Pipeline FPS Benchmark (Measured)

Run:
```bash
python ml/evaluation/evaluate_models.py
```

| Engine Configuration | Resolution | Frames | Avg Latency (ms) | P95 Latency (ms) | FPS |
| --- | --- | --- | --- | --- | --- |
| `opencv_fallback` + `behavioral_only` + `opencv_posture_and_motion` (CPU, blank frame) | 640×480 | 30 | 2.52 | 3.90 | 397.27 |

## 2. YOLOv8 vs YOLO11 Comparison Table

Run:
```bash
python ml/evaluation/compare_yolo_versions.py --data ml/datasets/alcohol_data.yaml \
  --weights ml/weights/alcohol_yolov8n.pt ml/weights/alcohol_yolov8s.pt \
            ml/weights/alcohol_yolo11n.pt ml/weights/alcohol_yolo11s.pt
```

| Model | Precision | Recall | mAP@50 | mAP@50–95 | Avg Latency (ms) | FPS |
| --- | --- | --- | --- | --- | --- | --- |
| `yolov8n` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `yolov8s` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `yolo11n` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `yolo11s` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |

## 3. Drowsiness Eye-State CNN Classification

Run:
```bash
python ml/training/train_drowsiness_cnn.py --data-dir ml/datasets/mrl_eye --epochs 25
```

Metrics written automatically to `ml/evaluation/outputs/drowsiness_cnn_report.json`:
- Macro Precision: `[TBD]`
- Macro Recall: `[TBD]`
- Macro F1-Score: `[TBD]`

## 4. Real-Time Lighting Robustness Test Matrix

| Lighting Condition | Face Detection Rate | Eye Closure False Alarms / 10 min | Yawn False Alarms / 10 min | Notes |
| --- | --- | --- | --- | --- |
| Bright Daylight (Front) | `[TBD]` | `[TBD]` | `[TBD]` | Baseline |
| Side Window Glare | `[TBD]` | `[TBD]` | `[TBD]` | Test backlight handling |
| Dim Cabin / Dusk | `[TBD]` | `[TBD]` | `[TBD]` | Expect lower landmark stability |
| Night / Infrared Camera | `[TBD]` | `[TBD]` | `[TBD]` | Requires IR-capable webcam |
| Wearing Eyeglasses | `[TBD]` | `[TBD]` | `[TBD]` | Watch glare reflections |

## 5. Known Failure Modes & Mitigation
- **Sunglasses / heavy glare:** Obscures eye landmarks; mitigated with brightness warning + head-pose backup cues.
- **Generic beverage containers:** COCO `bottle`/`cup` classes cannot distinguish water from alcohol; fine-tune custom weights via `train_yolo_alcohol.py`.
- **Intentional bending/reaching:** Can resemble a sudden posture drop; mitigated with temporal persistence and unresponsiveness motion-energy gating.
