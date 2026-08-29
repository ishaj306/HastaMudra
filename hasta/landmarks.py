"""Hand detection and landmark extraction (MediaPipe Tasks HandLandmarker).

mediapipe 1.0 removed the legacy ``mp.solutions.hands`` API, so this wraps the
Tasks API instead. It needs the ``hand_landmarker.task`` bundle on disk --
run ``python setup_model.py`` once to fetch it.

Two landmark sets come back per hand:

* ``image``  -- 21 points normalised to [0, 1] in image space. Used for drawing.
* ``world``  -- 21 points in metres, origin at the hand's geometric centre.
                Used for every geometric feature: it is already free of image
                aspect ratio and roughly free of camera distance.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

from . import config

# Landmark indices (MediaPipe hand topology).
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGERS: dict[str, tuple[int, int, int, int]] = {
    "thumb": (THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP),
    "index": (INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
    "middle": (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
    "ring": (RING_MCP, RING_PIP, RING_DIP, RING_TIP),
    "pinky": (PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
}
FINGER_NAMES = tuple(FINGERS)
TIPS = {name: joints[3] for name, joints in FINGERS.items()}

CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


class ModelMissingError(FileNotFoundError):
    """Raised when hand_landmarker.task has not been downloaded yet."""


@dataclass
class HandResult:
    """One detected hand."""

    image: np.ndarray      # (21, 3) normalised image coords
    world: np.ndarray      # (21, 3) metric coords, hand-centred
    handedness: str        # "Left" | "Right"
    score: float           # handedness confidence


def _to_array(landmarks) -> np.ndarray:
    return np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)


def physical_side(handedness_raw: str, swap: bool | None = None) -> str:
    """Map MediaPipe's raw handedness label to the performer's PHYSICAL hand.

    The preview is selfie-flipped and this build reports the opposite hand, so
    by default (``config.SWAP_HANDEDNESS``) the label is swapped. This affects
    only the reported side; it never touches the features, so classification is
    identical whichever way it is set. Calibrate with ``hasta.calibrate_hand``.
    """
    if swap is None:
        swap = config.SWAP_HANDEDNESS
    is_left = handedness_raw.lower().startswith("l")
    if swap:
        is_left = not is_left
    return "Left" if is_left else "Right"


class HandDetector:
    """Thin wrapper over HandLandmarker. Use as a context manager."""

    def __init__(
        self,
        model_path: Path | None = None,
        *,
        video_mode: bool = False,
        num_hands: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        path = Path(model_path or config.DETECTOR_PATH)
        if not path.exists():
            raise ModelMissingError(
                f"Hand landmark model not found at {path}.\n"
                "Run:  python setup_model.py"
            )
        self.video_mode = video_mode
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.VIDEO if video_mode else vision.RunningMode.IMAGE,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._detector = vision.HandLandmarker.create_from_options(options)

    # -- lifecycle ---------------------------------------------------------
    def __enter__(self) -> "HandDetector":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self._detector.close()

    # -- detection ---------------------------------------------------------
    def detect(self, rgb: np.ndarray, timestamp_ms: int | None = None) -> list[HandResult]:
        """Detect hands in an RGB uint8 image.

        ``timestamp_ms`` is required (and must strictly increase) in video mode.
        """
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        if self.video_mode:
            if timestamp_ms is None:
                raise ValueError("timestamp_ms is required in video mode")
            result = self._detector.detect_for_video(mp_image, timestamp_ms)
        else:
            result = self._detector.detect(mp_image)

        hands: list[HandResult] = []
        for i, image_lms in enumerate(result.hand_landmarks):
            category = result.handedness[i][0]
            hands.append(
                HandResult(
                    image=_to_array(image_lms),
                    world=_to_array(result.hand_world_landmarks[i]),
                    handedness=category.category_name,
                    score=float(category.score),
                )
            )
        return hands

    def detect_one(self, rgb: np.ndarray, timestamp_ms: int | None = None) -> HandResult | None:
        """Return the single most confident hand, or None."""
        hands = self.detect(rgb, timestamp_ms)
        if not hands:
            return None
        return max(hands, key=lambda h: h.score)


def draw_landmarks(bgr: np.ndarray, hand: HandResult, colour=(0, 220, 255)) -> np.ndarray:
    """Draw the skeleton onto a BGR frame, in place."""
    import cv2

    h, w = bgr.shape[:2]
    pts = [(int(x * w), int(y * h)) for x, y, _ in hand.image]
    for a, b in CONNECTIONS:
        cv2.line(bgr, pts[a], pts[b], colour, 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(bgr, p, 3, (255, 255, 255), -1, cv2.LINE_AA)
    return bgr
