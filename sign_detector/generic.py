import time
import numpy as np
from .base import SignDetectorBase


class GenericDetector(SignDetectorBase):
    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self._delay = cfg.get("dummy_delay_ms", 0) / 1000.0

    def predict(self, crop: np.ndarray, person_id=None) -> dict:
        if self._delay:
            time.sleep(self._delay)
        brightness = crop.mean()
        if brightness > 100:
            label, conf = "signing", 0.55
        else:
            label, conf = "not_signing", 0.80
        return {"label": label, "confidence": round(conf, 2), "raw": None}
