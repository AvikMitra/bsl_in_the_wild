"""benchmark_runner.py — Per-stage latency profiler for the BSL pipeline.

pipeline_fn must be the process() function from run.py, which returns
(people, timings) where timings is a dict of per-stage wall-clock ms values:
    detect_ms, track_ms, crop_ms, vit_ms, encoder_ms, nn_lookup_ms

Results dict structure:
    {
        "frames": int,
        "stages": {
            "<stage>": {"mean_ms": float, "median_ms": float,
                        "p95_ms": float, "min_ms": float, "max_ms": float}
        },
        "total": {"mean_ms": ..., "median_ms": ..., "p95_ms": ...,
                  "min_ms": ..., "max_ms": ..., "fps_mean": float},
    }
"""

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


def _stats(values):
    a = np.array(values, dtype=np.float64)
    return {
        "mean_ms":   round(float(np.mean(a)),              2),
        "median_ms": round(float(np.median(a)),            2),
        "p95_ms":    round(float(np.percentile(a, 95)),    2),
        "min_ms":    round(float(np.min(a)),               2),
        "max_ms":    round(float(np.max(a)),               2),
    }


def run_benchmark(pipeline_fn, video_source, n_frames=300,
                  output_path="results/benchmark.json"):
    """Profile pipeline_fn over n_frames and return a per-stage timings dict.

    Args:
        pipeline_fn : callable(frame) -> (people, timings_dict)
        video_source: cv2-compatible video source (path or device index)
        n_frames    : number of frames to process
        output_path : where to write the JSON results

    Returns:
        dict with keys "frames", "stages", "total"
    """
    cap = cv2.VideoCapture(video_source)
    stage_lists = defaultdict(list)
    total_list  = []
    frame_count = 0

    while frame_count < n_frames:
        ok, frame = cap.read()
        if not ok:
            break

        t0 = time.perf_counter()
        _, timings = pipeline_fn(frame)
        total_ms = (time.perf_counter() - t0) * 1000

        for key in _STAGE_KEYS:
            if key in timings:
                stage_lists[key].append(timings[key])
        total_list.append(total_ms)
        frame_count += 1

    cap.release()

    if not total_list:
        print("[benchmark] No frames processed.")
        return {}

    total_stats = _stats(total_list)
    total_stats["fps_mean"] = round(1000.0 / total_stats["mean_ms"], 2)

    results = {
        "frames": frame_count,
        "stages": {
            _STAGE_LABELS.get(k, k): _stats(v)
            for k, v in stage_lists.items()
        },
        "total": total_stats,
    }

    # ── Print table (matches Table 3 in the paper) ────────────────────────────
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
