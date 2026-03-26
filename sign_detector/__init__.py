import yaml
from .generic import GenericDetector
from .mediapipe_detector import MediapipeDetector
from .cslr2_detector import CSLR2Detector

_registry = {
    "generic": GenericDetector,
    "mediapipe": MediapipeDetector,
    "cslr2": CSLR2Detector,
}


def load_detector(config_path="config.yaml"):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    name = cfg.get("detector", "generic")
    detector_cfg = cfg.get("sign_detector", {}).get(name, {})
    if name not in _registry:
        raise ValueError(f"Unknown detector '{name}'. Options: {list(_registry)}")
    return _registry[name](detector_cfg)
