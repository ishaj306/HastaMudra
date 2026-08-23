"""Project paths and shared constants."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
IMAGE_DIR = DATA_DIR / "images"        # data/images/<hasta>/*.jpg
LANDMARK_CSV = DATA_DIR / "landmarks.csv"

MODEL_DIR = ROOT / "models"
CLASSIFIER_PATH = MODEL_DIR / "hasta_clf.joblib"
DETECTOR_PATH = MODEL_DIR / "hand_landmarker.task"

REPORT_DIR = ROOT / "reports"

# Official MediaPipe hand landmark bundle (~7.5 MB). Fetched by setup_model.py.
DETECTOR_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

for _d in (DATA_DIR, MODEL_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)
