import logging
from typing import List

from app.ml import model_registry
from app.ml.autoencoder_service import autoencoder_manager
from app.ml.model_service import model_manager
from app.ml.response_validator import ModelResponseError

logger = logging.getLogger("ids.combined")


def _verdict(is_attack: bool, is_anomaly: bool):
    if is_attack and is_anomaly:
        return "attack", "high"
    if is_attack:
        return "attack", "medium"
    if is_anomaly:
        return "suspicious", "medium"
    return "normal", "none"


class CombinedPredictor:
    """One interface that runs the classifier and the autoencoder together."""

    def predict(self, rows: List[List[float]]):
        model_version, preds = model_manager.predict(rows)
        ae_version, threshold, ae_results = autoencoder_manager.score(rows)

        if model_version != ae_version:
            raise ModelResponseError("Model version changed during the request")

        benign_label = model_registry.get_version_info(model_version)["labels"][0]

        results = []
        for p, a in zip(preds, ae_results):
            is_attack = p["label"] != benign_label
            is_anomaly = a["is_anomaly"]
            verdict, severity = _verdict(is_attack, is_anomaly)
            results.append(
                {
                    "label": p["label"],
                    "confidence": p["confidence"],
                    "reconstruction_error": a["reconstruction_error"],
                    "anomaly_score": a["anomaly_score"],
                    "is_attack": is_attack,
                    "is_anomaly": is_anomaly,
                    "verdict": verdict,
                    "severity": severity,
                }
            )
        return {"model_version": model_version, "threshold": threshold, "results": results}


combined_predictor = CombinedPredictor()