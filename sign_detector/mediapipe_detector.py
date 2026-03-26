import os
import numpy as np
import mediapipe as mp
from .base import SignDetectorBase


class MediapipeDetector(SignDetectorBase):
    def __init__(self, cfg: dict):
        super().__init__(cfg)
        opts = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=self._model_path()),
            num_hands=2,
            min_hand_detection_confidence=cfg.get("min_hand_detection_confidence", 0.7),
            min_hand_presence_confidence=cfg.get("min_hand_presence_confidence", 0.7),
            min_tracking_confidence=cfg.get("min_tracking_confidence", 0.5),
        )
        self.landmarker = mp.tasks.vision.HandLandmarker.create_from_options(opts)

    def _model_path(self):
        p = os.path.join(os.path.dirname(__file__), "..", "models", "hand_landmarker.task")
        if not os.path.exists(p):
            raise FileNotFoundError(
                "Download hand_landmarker.task from:\n"
                "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                "hand_landmarker/float16/1/hand_landmarker.task\n"
                f"and place it at: {p}"
            )
        return p

    def predict(self, crop: np.ndarray, person_id=None) -> dict:
        rgb = crop[:, :, ::-1]
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect(mp_img)
        if not result.hand_landmarks:
            return {"label": "not_signing", "confidence": 0.9, "raw": result}
        conf = 0.65 if len(result.hand_landmarks) == 1 else 0.80
        return {"label": "signing", "confidence": conf, "raw": result}
