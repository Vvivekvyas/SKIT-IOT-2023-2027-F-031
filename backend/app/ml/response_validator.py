import math
from typing import List


class ModelResponseError(RuntimeError):
    """Raised when a model returns output that is not safe to send to the user."""


def _is_number(x) -> bool:
    return (
        isinstance(x, (int, float))
        and not isinstance(x, bool)
        and not math.isnan(x)
        and not math.isinf(x)
    )


def validate_classifier_output(results, labels: List[str], expected_rows: int):
    if not isinstance(results, list) or len(results) != expected_rows:
        raise ModelResponseError("Classifier returned a wrong number of results")
    for i, r in enumerate(results):
        if not isinstance(r, dict):
            raise ModelResponseError(f"Classifier result {i} is not an object")
        if r.get("label") not in labels:
            raise ModelResponseError(f"Classifier result {i} has an unknown label")
        conf = r.get("confidence")
        if not _is_number(conf) or conf < 0 or conf > 1:
            raise ModelResponseError(f"Classifier result {i} has a bad confidence")


def validate_autoencoder_output(errors, expected_rows: int):
    if not isinstance(errors, list) or len(errors) != expected_rows:
        raise ModelResponseError("Autoencoder returned a wrong number of results")
    for i, e in enumerate(errors):
        if not _is_number(e) or e < 0:
            raise ModelResponseError(f"Autoencoder result {i} has a bad error value")