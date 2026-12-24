import logging
import math
from typing import Optional

from app.ml import model_registry
from app.ml.autoencoder_service import (
    DEFAULT_THRESHOLD,
    _build_service as _build_autoencoder,
)
from app.ml.model_service import _build_service as _build_classifier
from app.ml.response_validator import (
    ModelResponseError,
    validate_autoencoder_output,
    validate_classifier_output,
)

logger = logging.getLogger("ids.modelcheck")


def validate_version_metadata(info: dict) -> Optional[str]:
    """Returns None if the metadata is good, otherwise a short error text."""
    labels = info.get("labels")
    if (
        not isinstance(labels, list)
        or len(labels) < 2
        or not all(isinstance(x, str) and x.strip() for x in labels)
        or len(set(labels)) != len(labels)
    ):
        return "labels must be a list of at least 2 unique, non-empty strings"

    n = info.get("num_features")
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0 or n > 500:
        return "num_features must be a whole number between 1 and 500"

    thr = info.get("ae_threshold", DEFAULT_THRESHOLD)
    if (
        isinstance(thr, bool)
        or not isinstance(thr, (int, float))
        or not math.isfinite(thr)
        or thr <= 0
    ):
        return "ae_threshold must be a number greater than 0"

    return None


def run_self_check(version: str) -> dict:
    """Dry-run a model version with sample rows and validate what comes back.
    Does not change the active version."""
    checks = []

    def add(name: str, passed: bool, detail: str = ""):
        checks.append({"check": name, "passed": passed, "detail": detail})

    try:
        info = model_registry.get_version_info(version)
    except (KeyError, ValueError) as e:
        add("version_exists", False, str(e))
        return {"version": version, "passed": False, "checks": checks}
    add("version_exists", True)

    error = validate_version_metadata(info)
    add("metadata_valid", error is None, error or "")
    if error:
        return {"version": version, "passed": False, "checks": checks}

    n = info["num_features"]
    rows = [[0.0] * n, [0.5] * n]

    try:
        clf = _build_classifier(version, info)
        preds = clf.predict(rows)
        validate_classifier_output(preds, info["labels"], len(rows))
        add("classifier_output_valid", True)
    except ModelResponseError as e:
        add("classifier_output_valid", False, str(e))
    except Exception:
        logger.exception("Classifier self-check crashed for %s", version)
        add("classifier_output_valid", False, "Classifier raised an error")

    try:
        threshold = info.get("ae_threshold", DEFAULT_THRESHOLD)
        ae = _build_autoencoder(version, n, threshold)
        errors = ae.reconstruction_errors(rows)
        validate_autoencoder_output(errors, len(rows))
        add("autoencoder_output_valid", True)
    except ModelResponseError as e:
        add("autoencoder_output_valid", False, str(e))
    except Exception:
        logger.exception("Autoencoder self-check crashed for %s", version)
        add("autoencoder_output_valid", False, "Autoencoder raised an error")

    return {
        "version": version,
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
    }