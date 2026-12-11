"""Pytest wrapper around the synthetic self-test plus model-loading checks.

Needs no camera and no downloaded MediaPipe bundle: everything here uses the
synthetic hands from ``hasta.selftest``.
"""

from __future__ import annotations

import numpy as np
import pytest

from hasta import config, selftest
from hasta.features import FEATURE_COLUMNS, SHAPE_COLUMNS, extract
from hasta.recognizer import Recognizer, load_recognizers


@pytest.fixture
def rng():
    return np.random.default_rng(selftest.RNG_SEED)


def test_features_are_invariant_to_rotation_scale_and_handedness(rng):
    selftest.check_invariance(rng)


def test_handedness_swap_only_changes_reported_side():
    selftest.check_handedness()


def test_two_hand_pipeline_trains_and_predicts(rng):
    selftest.check_samyukta(rng)


def test_full_selftest_passes():
    assert selftest.main() == 0


def test_feature_vector_shape(rng):
    vector = extract(selftest.synth_hand("pataka", rng))
    assert vector.shape == (len(FEATURE_COLUMNS),)
    assert np.isfinite(vector).all()
    assert set(SHAPE_COLUMNS) <= set(FEATURE_COLUMNS)


@pytest.mark.skipif(not config.CLASSIFIER_PATH.exists(), reason="no committed model")
@pytest.mark.filterwarnings("ignore::UserWarning")  # sklearn version-mismatch warning
def test_committed_single_hand_model_loads_and_predicts(rng):
    recognizer = Recognizer()
    prediction = recognizer.predict(selftest.synth_hand("pataka", rng))

    assert prediction.label in recognizer.classes
    assert 0.0 <= prediction.confidence <= 1.0
    assert sum(prediction.probabilities.values()) == pytest.approx(1.0)
    assert len(prediction.top(3)) == 3


def test_missing_models_load_as_none(tmp_path):
    single, pair = load_recognizers(tmp_path / "nope.joblib", tmp_path / "nope2.joblib")
    assert single is None and pair is None


def test_missing_model_raises_with_training_hint(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m hasta.train"):
        Recognizer(tmp_path / "absent.joblib")
