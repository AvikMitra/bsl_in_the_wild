import cv2
import numpy as np

COLOURS = [
    (52, 199, 89),
    (255, 149, 0),
    (10, 132, 255),
    (255, 59, 48),
    (175, 82, 222),
    (90, 200, 250),
]


def draw_results(frame: np.ndarray, people: list[dict]) -> np.ndarray:
    out = frame.copy()

    for p in people:
        x1, y1, x2, y2 = p["bbox"]
        pid = p.get("id", 0)
        prediction = p.get("prediction", {})
        colour = COLOURS[pid % len(COLOURS)]
        label = prediction.get("label", "?")
        conf = prediction.get("confidence", 0.0)

        cv2.rectangle(out, (x1, y1), (x2, y2), colour, 2)

        tag = f"#{pid}  {label}  {conf:.0%}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        ty = max(y1 - 8, th + 4)
        cv2.rectangle(out, (x1, ty - th - 4), (x1 + tw + 8, ty + 2), colour, -1)
        cv2.putText(out, tag, (x1 + 4, ty - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    if people and "fps" in people[0]:
        cv2.putText(out, f"{people[0]['fps']:.1f} fps", (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1, cv2.LINE_AA)

    _draw_quit_hint(out)

    return out


def _draw_quit_hint(frame: np.ndarray):
    h, w = frame.shape[:2]
    label = "press Q to quit"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    pad = 8
    x1 = w - tw - pad * 2 - 10
    y1 = h - th - pad * 2 - 10
    x2 = w - 10
    y2 = h - 10
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    cv2.putText(frame, label, (x1 + pad, y2 - pad),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)