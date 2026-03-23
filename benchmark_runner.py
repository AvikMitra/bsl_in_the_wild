import time
import json
import os
import cv2
import numpy as np
from pathlib import Path


def run_benchmark(pipeline_fn, video_source, n_frames=300, output_path="results/benchmark.json"):
    cap = cv2.VideoCapture(video_source)
    timings = []
    frame_count = 0

    while frame_count < n_frames:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        pipeline_fn(frame)
        t1 = time.perf_counter()
        timings.append(round((t1 - t0) * 1000, 2))
        frame_count += 1

    cap.release()

    if not timings:
        print("No frames processed.")
        return

    results = {
        "frames": frame_count,
        "mean_ms": round(np.mean(timings), 2),
        "median_ms": round(np.median(timings), 2),
        "p95_ms": round(np.percentile(timings, 95), 2),
        "min_ms": round(np.min(timings), 2),
        "max_ms": round(np.max(timings), 2),
        "fps_mean": round(1000 / np.mean(timings), 2),
    }

    print("\nBenchmark results:")
    for k, v in results.items():
        print(f"  {k}: {v}")

    Path(os.path.dirname(output_path)).mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    return results
