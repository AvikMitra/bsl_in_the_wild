import numpy as np
from ultralytics import YOLO


class PersonDetector:
    def __init__(self, model_path="yolov8n.pt", conf=0.5, iou=0.4, device="mps"):
        self.model = YOLO(model_path)
        self.conf = conf
        self.iou = iou
        self.device = device

    def detect(self, frame: np.ndarray) -> list[dict]:
        results = self.model(
            frame,
            classes=[0],
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )
        people = []
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            people.append({"bbox": (x1, y1, x2, y2), "conf": float(box.conf[0])})
        return people
