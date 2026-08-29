"""Project paths and shared constants."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
IMAGE_DIR = DATA_DIR / "images"        # data/images/<hasta>/*.jpg

# Asamyukta (single-hand) samples and model -- the original pipeline, unchanged.
LANDMARK_CSV = DATA_DIR / "landmarks.csv"

MODEL_DIR = ROOT / "models"
CLASSIFIER_PATH = MODEL_DIR / "hasta_clf.joblib"

# Samyukta (two-hand) samples and model -- a separate, parallel path. Two hands
# form one mudra, so the features and the classifier are distinct from the
# single-hand ones. Kept in their own files so nothing about the existing
# Asamyukta model is disturbed.
SAMYUKTA_CSV = DATA_DIR / "landmarks_samyukta.csv"
SAMYUKTA_CLASSIFIER_PATH = MODEL_DIR / "hasta_samyukta_clf.joblib"

DETECTOR_PATH = MODEL_DIR / "hand_landmarker.task"

REPORT_DIR = ROOT / "reports"

# --- Handedness -----------------------------------------------------------
# The preview is selfie-flipped, and MediaPipe's handedness label for this
# build is the OPPOSITE of the performer's physical hand. SWAP_HANDEDNESS
# corrects the *reported* hand side (RIGHT/LEFT) without touching the feature
# space -- classification is unaffected either way.
#
# Resolution order: HASTA_SWAP_HANDEDNESS env var > .hasta.json (written by
# `python -m hasta.calibrate_hand`) > default True. Calibrate once per camera.
SETTINGS_PATH = ROOT / ".hasta.json"


def _load_swap_handedness() -> bool:
    env = os.environ.get("HASTA_SWAP_HANDEDNESS")
    if env is not None:
        return env not in ("0", "false", "False", "")
    try:
        import json
        return bool(json.loads(SETTINGS_PATH.read_text()).get("swap_handedness", True))
    except Exception:
        return True


SWAP_HANDEDNESS = _load_swap_handedness()

# Official MediaPipe hand landmark bundle (~7.5 MB). Fetched by setup_model.py.
DETECTOR_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

for _d in (DATA_DIR, MODEL_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)
