"""Evaluation utilities: precision, recall, F1-score, confusion matrix, and FPS plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np


def evaluate_predictions(
    y_true: List[int],
    y_pred: List[int],
    class_names: List[str],
    output_dir: Path,
    title: str = "Model Evaluation",
) -> Dict[str, object]:
    """Compute exact classification metrics and save confusion matrix PNG + JSON report."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import (
        ConfusionMatrixDisplay,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = {
        "title": title,
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "classification_report": classification_report(
            y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
        ),
    }

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_dir / f"{title.lower().replace(' ', '_')}_cm.png", dpi=150)
    plt.close(fig)

    json_path = output_dir / f"{title.lower().replace(' ', '_')}_metrics.json"
    json_path.write_text(json.dumps(metrics, indent=2))
    return metrics


def benchmark_pipeline_fps(num_frames: int = 30, width: int = 640, height: int = 480) -> Dict[str, float]:
    """Measure real local CPU latency/FPS of the live backend pipeline on blank test frames."""
    import sys
    import time

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from backend.app.pipeline import MonitoringPipeline

    pipe = MonitoringPipeline()
    frame = np.full((height, width, 3), 120, dtype=np.uint8)
    # Warm up
    pipe.process_frame(frame, timestamp=0.0)

    latencies = []
    for i in range(num_frames):
        t0 = time.perf_counter()
        pipe.process_frame(frame, timestamp=0.2 * (i + 1))
        latencies.append((time.perf_counter() - t0) * 1000.0)
    pipe.close()

    avg_ms = float(np.mean(latencies))
    return {
        "frames": num_frames,
        "resolution": f"{width}x{height}",
        "avg_latency_ms": round(avg_ms, 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        "fps": round(1000.0 / max(1e-3, avg_ms), 2),
        "engines": pipe.engines_info(),
    }


if __name__ == "__main__":
    print(json.dumps(benchmark_pipeline_fps(), indent=2))
