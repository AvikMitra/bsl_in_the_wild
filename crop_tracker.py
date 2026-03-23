import numpy as np


def crop_person(frame: np.ndarray, bbox: tuple, pad: float = 0.1) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    h, w = frame.shape[:2]
    pad_x = int((x2 - x1) * pad)
    pad_y = int((y2 - y1) * pad)
    x1c = max(0, x1 - pad_x)
    y1c = max(0, y1 - pad_y)
    x2c = min(w, x2 + pad_x)
    y2c = min(h, y2 + pad_y)
    return frame[y1c:y2c, x1c:x2c]


def assign_ids(prev_ids: dict, current_boxes: list[dict], iou_threshold=0.4) -> list[dict]:
    if not prev_ids:
        for i, p in enumerate(current_boxes):
            p["id"] = i
        return current_boxes

    for person in current_boxes:
        best_id, best_iou = None, 0.0
        for pid, pbox in prev_ids.items():
            iou = _iou(person["bbox"], pbox)
            if iou > best_iou:
                best_iou = iou
                best_id = pid
        if best_iou >= iou_threshold:
            person["id"] = best_id
        else:
            person["id"] = max(prev_ids.keys(), default=-1) + 1

    return current_boxes


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a + area_b - inter)
