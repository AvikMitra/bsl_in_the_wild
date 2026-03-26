import cv2
import time
import yaml
import argparse
from person_detector import PersonDetector
from crop_tracker import crop_person, assign_ids
from renderer import draw_results
from sign_detector import load_detector
from sign_detector.cslr2_detector import CSLR2Detector
from benchmark_runner import run_benchmark


def build_pipeline(cfg_path="config.yaml"):
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    detector = PersonDetector(
        model_path=cfg["person_model"],
        conf=cfg["confidence_threshold"],
        iou=cfg["iou_threshold"],
        device=cfg["device"],
    )
    sign_model = load_detector(cfg_path)
    prev_ids = {}

    def process(frame):
        """Run the full pipeline on one frame.

        Returns:
            people   : list of per-person dicts (bbox, id, prediction)
            timings  : dict of per-stage wall-clock times in ms
                       Keys: detect_ms, track_ms, crop_ms,
                             vit_ms, encoder_ms, nn_lookup_ms
        """
        nonlocal prev_ids
        timings = {}

        t0 = time.perf_counter()
        people = detector.detect(frame)
        timings["detect_ms"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        people = assign_ids(prev_ids, people)
        prev_ids = {p["id"]: p["bbox"] for p in people}
        timings["track_ms"] = (time.perf_counter() - t0) * 1000

        vit_ms = encoder_ms = nn_ms = 0.0
        for p in people:
            t0 = time.perf_counter()
            crop = crop_person(frame, p["bbox"])
            timings.setdefault("crop_ms", 0.0)
            timings["crop_ms"] += (time.perf_counter() - t0) * 1000

            if crop.size == 0:
                p["prediction"] = {"label": "?", "confidence": 0.0}
                continue
            p["prediction"] = sign_model.predict(crop, person_id=p["id"])

            if isinstance(sign_model, CSLR2Detector):
                inner = sign_model.get_stage_timings()
                vit_ms     += inner.get("vit_ms", 0.0)
                encoder_ms += inner.get("encoder_ms", 0.0)
                nn_ms      += inner.get("nn_lookup_ms", 0.0)

        timings["vit_ms"]       = vit_ms
        timings["encoder_ms"]   = encoder_ms
        timings["nn_lookup_ms"] = nn_ms
        return people, timings

    return process, cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()

    process, cfg = build_pipeline(args.config)
    src = cfg["input"]["source"]

    if args.benchmark:
        print(f"Benchmarking on source: {src}")
        run_benchmark(
            pipeline_fn=process,
            video_source=src,
            output_path=cfg["benchmark"]["output_path"],
        )
        return

    cap = cv2.VideoCapture(src)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["input"]["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["input"]["height"])
    prev_time = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        people, _ = process(frame)
        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now
        if people:
            people[0]["fps"] = fps
        out = draw_results(frame, people)
        cv2.imshow("BSL Pipeline", out)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
