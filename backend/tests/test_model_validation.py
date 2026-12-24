import pytest

from app.ml.model_check import run_self_check, validate_version_metadata
from app.ml.response_validator import (
    ModelResponseError,
    validate_autoencoder_output,
    validate_classifier_output,
)

LABELS = ["BENIGN", "ATTACK"]


def test_good_classifier_output_passes():
    validate_classifier_output([{"label": "BENIGN", "confidence": 0.9}], LABELS, 1)


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [{"label": "HACKED", "confidence": 0.9}],
        [{"label": "BENIGN", "confidence": 1.5}],
        [{"label": "BENIGN", "confidence": -0.1}],
        [{"label": "BENIGN", "confidence": float("nan")}],
        [{"label": "BENIGN"}],
        ["BENIGN"],
    ],
)
def test_bad_classifier_output_blocked(bad):
    with pytest.raises(ModelResponseError):
        validate_classifier_output(bad, LABELS, 1)


def test_good_autoencoder_output_passes():
    validate_autoencoder_output([0.2, 0.7], 2)


@pytest.mark.parametrize(
    "bad, rows",
    [([-1.0], 1), ([float("inf")], 1), ([float("nan")], 1), ([0.1], 2), ([True], 1)],
)
def test_bad_autoencoder_output_blocked(bad, rows):
    with pytest.raises(ModelResponseError):
        validate_autoencoder_output(bad, rows)


def test_good_metadata_passes():
    assert validate_version_metadata({"labels": LABELS, "num_features": 10}) is None


@pytest.mark.parametrize(
    "info",
    [
        {"labels": ["ONLY"], "num_features": 10},
        {"labels": ["A", "A"], "num_features": 10},
        {"labels": LABELS, "num_features": 0},
        {"labels": LABELS, "num_features": 10, "ae_threshold": 0},
        {"labels": LABELS, "num_features": 10, "ae_threshold": float("nan")},
        {"labels": LABELS},
    ],
)
def test_bad_metadata_blocked(info):
    assert validate_version_metadata(info) is not None


def test_self_check_passes_for_v1():
    assert run_self_check("v1")["passed"] is True


def test_self_check_fails_for_missing_version():
    assert run_self_check("v999")["passed"] is False