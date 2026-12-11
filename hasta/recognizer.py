"""Load a trained classifier and turn a detected hand into a prediction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from . import config
from .features import FEATURE_COLUMNS, PAIR_COLUMNS, extract, extract_pair
from .hastas import Hasta, get
from .landmarks import HandResult


@dataclass
class Prediction:
    label: str
    confidence: float
    probabilities: dict[str, float]

    @property
    def hasta(self) -> Hasta | None:
        return get(self.label)

    @property
    def name(self) -> str:
        h = self.hasta
        return h.name if h else self.label

    def top(self, n: int = 3) -> list[tuple[str, float]]:
        return sorted(self.probabilities.items(), key=lambda kv: -kv[1])[:n]


class Recognizer:
    def __init__(self, model_path: Path | None = None) -> None:
        path = Path(model_path or config.CLASSIFIER_PATH)
        if not path.exists():
            raise FileNotFoundError(
                f"No trained model at {path}.\nTrain one first:  python -m hasta.train"
            )
        # joblib files are pickles: loading one runs code. Only load models you
        # trained yourself or obtained from a source you trust.
        bundle = joblib.load(path)
        self.pipeline = bundle["pipeline"]
        self.metadata: dict = bundle.get("metadata", {})
        self.columns: list[str] = self.metadata.get("feature_columns", FEATURE_COLUMNS)
        self._indices = [FEATURE_COLUMNS.index(c) for c in self.columns]
        self.classes: list[str] = list(self.pipeline.classes_)

    def predict(self, hand: HandResult) -> Prediction:
        vector = extract(hand)[self._indices].reshape(1, -1)
        probs = _probabilities(self.pipeline, vector)
        order = int(np.argmax(probs))
        return Prediction(
            label=str(self.classes[order]),
            confidence=float(probs[order]),
            probabilities={str(c): float(p) for c, p in zip(self.classes, probs)},
        )


def _probabilities(pipeline, vector: np.ndarray) -> np.ndarray:
    """Class probabilities; decision_function scores are softmaxed as a fallback."""
    if hasattr(pipeline, "predict_proba"):
        return pipeline.predict_proba(vector)[0]
    scores = np.atleast_2d(pipeline.decision_function(vector))[0]
    exp = np.exp(scores - scores.max())
    return exp / exp.sum()


class SamyuktaRecognizer:
    """Two-hand (Samyukta) classifier. Mirror of ``Recognizer`` for hand pairs."""

    def __init__(self, model_path: Path | None = None) -> None:
        path = Path(model_path or config.SAMYUKTA_CLASSIFIER_PATH)
        if not path.exists():
            raise FileNotFoundError(
                f"No trained two-hand model at {path}.\n"
                "Train one first:  python -m hasta.train --category samyukta"
            )
        # joblib files are pickles: loading one runs code. Only load models you
        # trained yourself or obtained from a source you trust.
        bundle = joblib.load(path)
        self.pipeline = bundle["pipeline"]
        self.metadata: dict = bundle.get("metadata", {})
        self.columns: list[str] = self.metadata.get("feature_columns", PAIR_COLUMNS)
        self._indices = [PAIR_COLUMNS.index(c) for c in self.columns]
        self.classes: list[str] = list(self.pipeline.classes_)

    def predict(self, hands: list[HandResult]) -> Prediction:
        vector = extract_pair(hands)[self._indices].reshape(1, -1)
        probs = _probabilities(self.pipeline, vector)
        order = int(np.argmax(probs))
        return Prediction(
            label=str(self.classes[order]),
            confidence=float(probs[order]),
            probabilities={str(c): float(p) for c, p in zip(self.classes, probs)},
        )


def load_recognizers(
    asamyukta_path: Path | None = None,
    samyukta_path: Path | None = None,
) -> tuple["Recognizer | None", "SamyuktaRecognizer | None"]:
    """Load whichever models exist. Either may be None if not yet trained."""
    single = pair = None
    try:
        single = Recognizer(asamyukta_path)
    except FileNotFoundError:
        pass
    try:
        pair = SamyuktaRecognizer(samyukta_path)
    except FileNotFoundError:
        pass
    return single, pair
