import json
import os
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

_STAGE_KEYS = [
    "detect_ms",
    "track_ms",
    "crop_ms",
    "vit_ms",
    "encoder_ms",
    "nn_lookup_ms",
]

_STAGE_LABELS = {
    "detect_ms":    "YOLOv8n person detection",
    "track_ms":     "IoU tracking",
    "crop_ms":      "Crop extraction",
    "vit_ms":       "ViT-B/16 feature extract",
    "encoder_ms":   "Sign encoder (T=32)",
    "nn_lookup_ms": "Nearest-neighbour lookup",
}


def _stats(vals):
    a = np.array(vals, dtype=np.float64)
    return {
        "mean_ms":   round(float(np.mean(a)),           2),
        "median_ms": round(float(np.median(a)),         2),
        "p95_ms":    round(float(np.percentile(a, 95)), 2),
        "min_ms":    round(float(np.min(a)),            2),
        "max_ms":    round(float(np.max(a)),            2),
    }


def run_benchmark(pipeline_fn, video_source, n_frames=300,
                  output_path="results/benchmark.json"):
    cap = cv2.VideoCapture(video_source)
    stages = defaultdict(list)
    totals = []
    n = 0

    while n < n_frames:
        ok, frame = cap.read()
        if not ok:
            break

        t0 = time.perf_counter()
        _, timings = pipeline_fn(frame)
        totals.append((time.perf_counter() - t0) * 1000)

        for key in _STAGE_KEYS:
            if key in timings:
                stages[key].append(timings[key])
        n += 1

    cap.release()

    if not totals:
        print("[benchmark] No frames processed.")
        return {}

    total = _stats(totals)
    total["fps_mean"] = round(1000.0 / total["mean_ms"], 2)

    results = {
        "frames": n,
        "stages": {
            _STAGE_LABELS.get(k, k): _stats(v)
            for k, v in stages.items()
        },
        "total": total,
    }

    print(f"\n{'Stage':<35}  {'mean ms':>8}  {'p95 ms':>8}")
    print("-" * 57)
    for label, s in results["stages"].items():
        print(f"  {label:<33}  {s['mean_ms']:>8.1f}  {s['p95_ms']:>8.1f}")
    print("-" * 57)
    t = results["total"]
    print(f"  {'Total (1 person)':<33}  {t['mean_ms']:>8.1f}  {t['p95_ms']:>8.1f}")
    print(f"  {'Effective FPS':<33}  {t['fps_mean']:>8.1f}")

    Path(os.path.dirname(output_path) or ".").mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[benchmark] Results saved to {output_path}")

    return results
