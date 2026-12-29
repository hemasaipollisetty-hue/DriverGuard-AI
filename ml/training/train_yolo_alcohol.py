"""Train and fine-tune YOLOv8 or YOLO11 models for alcohol-container detection.

Usage (requires ultralytics + torch and dataset under ml/datasets/alcohol/):
  python ml/training/train_yolo_alcohol.py --model yolo11n.pt --epochs 60 --imgsz 640
  python ml/training/train_yolo_alcohol.py --model yolov8n.pt --epochs 60 --imgsz 640
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv8/YOLO11 alcohol container detector")
    parser.add_argument("--data", type=str, default="ml/datasets/alcohol_data.yaml", help="Path to YOLO data YAML")
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="Base weights (yolo11n.pt, yolov8n.pt, etc.)")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="0", help="'0' for GPU or 'cpu'")
    parser.add_argument("--project", type=str, default="ml/evaluation/outputs/yolo_runs")
    parser.add_argument("--name", type=str, default="alcohol_detector")
    parser.add_argument("--export-onnx", action="store_true", help="Also export best.pt to ONNX")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError as exc:
        raise SystemExit("Please install ultralytics first: pip install ultralytics torch") from exc

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"Dataset YAML not found: {data_path}")

    model = YOLO(args.model)
    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        patience=15,
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.4,  # Helps robustness across bright/dim cabin lighting
        degrees=10.0,
        fliplr=0.5,
        mosaic=1.0,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if best_pt.exists():
        stem = Path(args.model).stem
        dst = Path("ml/weights") / f"alcohol_{stem}.pt"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, dst)
        print(f"Copied best weights to: {dst}")

        if args.export_onnx:
            exported = YOLO(str(best_pt)).export(format="onnx", imgsz=args.imgsz, simplify=True)
            print(f"Exported ONNX model: {exported}")


if __name__ == "__main__":
    main()
