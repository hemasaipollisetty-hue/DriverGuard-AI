"""Compare YOLOv8 vs YOLO11 model variants on accuracy (mAP50, mAP50-95) and FPS.

Usage:
  python ml/evaluation/compare_yolo_versions.py --data ml/datasets/alcohol_data.yaml
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark YOLOv8n/s vs YOLO11n/s")
    parser.add_argument("--data", type=str, default="ml/datasets/alcohol_data.yaml")
    parser.add_argument("--weights", nargs="+", default=["yolov8n.pt", "yolov8s.pt", "yolo11n.pt", "yolo11s.pt"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--runs", type=int, default=40, help="Inference timing iterations")
    parser.add_argument("--out-csv", type=str, default="ml/evaluation/outputs/yolo_comparison.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError as exc:
        raise SystemExit("Install ultralytics to run YOLO benchmarks.") from exc

    dummy = np.zeros((args.imgsz, args.imgsz, 3), dtype=np.uint8)
    rows = []

    for w in args.weights:
        wp = Path(w)
        if not wp.exists():
            print(f"[skip] weight not found locally: {w}")
            continue

        model = YOLO(str(wp))
        metrics = model.val(data=args.data, imgsz=args.imgsz, verbose=False)

        # Warm-up
        for _ in range(5):
            model.predict(source=dummy, verbose=False)

        t0 = time.perf_counter()
        for _ in range(args.runs):
            model.predict(source=dummy, verbose=False)
        total_s = time.perf_counter() - t0
        avg_ms = (total_s / args.runs) * 1000.0
        fps = args.runs / max(1e-6, total_s)

        rows.append(
            {
                "model": wp.name,
                "precision": round(float(metrics.box.mp), 4),
                "recall": round(float(metrics.box.mr), 4),
                "map50": round(float(metrics.box.map50), 4),
                "map50_95": round(float(metrics.box.map), 4),
                "avg_latency_ms": round(avg_ms, 2),
                "fps": round(fps, 1),
            }
        )

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with out_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved comparison to {out_path}")
    else:
        print("No local weights evaluated. Train or download weights into ml/weights/ first.")


if __name__ == "__main__":
    main()
