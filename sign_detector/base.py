from abc import ABC, abstractmethod
import numpy as np


class SignDetectorBase(ABC):
    def __init__(self, cfg: dict):
        self.cfg = cfg

    @abstractmethod
    def predict(self, crop: np.ndarray, person_id=None) -> dict:
        pass

    def warmup(self):
        dummy = np.zeros((224, 224, 3), dtype=np.uint8)
        self.predict(dummy)

    def name(self) -> str:
        return self.__class__.__name__
