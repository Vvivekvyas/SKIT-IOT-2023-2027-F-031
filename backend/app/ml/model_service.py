import logging
import math
import threading
from abc import ABC, abstractmethod
from typing import List

from app.ml import model_registry
from app.ml.response_validator import validate_classifier_output

logger = logging.getLogger("ids.model")

MAX_BATCH_SIZE = 100


class BaseModelService(ABC):
    """Interface every model must follow. API code only talks to this."""

    def __init__(self, version: str, info: dict):
        self.version = version
        self.info = info

    @abstractmethod
    def predict(self, rows: List[List[float]]) -> List[dict]:
        ...


class PlaceholderModelService(BaseModelService):
    """Temporary model for the prototype.
    Replace with the real VAE + FT-Transformer service when Nancy's model is ready."""

    def predict(self, rows):
        labels = self.info["labels"]
        results = []
        for row in rows:
            score = sum(abs(x) for x in row) / max(len(row), 1)
            attack_prob = 1 - 1 / (1 + score)  # squashed to 0..1
            if attack_prob >= 0.5:
                label, conf = labels[-1], attack_prob
            else:
                label, conf = labels[0], 1 - attack_prob
            results.append({"label": label, "confidence": round(conf, 4)})
        return results


def _build_service(version: str, info: dict) -> BaseModelService:
    # Real model loading goes here later: if info["artifact"]: return RealModelService(...)
    return PlaceholderModelService(version, info)


class ModelManager:
    def __init__(self):
        self._lock = threading.Lock()
        self._service = None

    def _ensure_loaded(self):
        active = model_registry.get_active_version()
        if self._service is None or self._service.version != active:
            info = model_registry.get_version_info(active)
            self._service = _build_service(active, info)
            logger.info("Loaded model version %s", active)

    def current(self) -> BaseModelService:
        with self._lock:
            self._ensure_loaded()
            return self._service

    def predict(self, rows: List[List[float]]):
        service = self.current()
        self._validate(rows, service.info["num_features"])
        results = service.predict(rows)
        validate_classifier_output(results, service.info["labels"], len(rows))
        return service.version, results

    @staticmethod
    def _validate(rows, num_features):
        if not rows:
            raise ValueError("No rows given")
        if len(rows) > MAX_BATCH_SIZE:
            raise ValueError(f"Max {MAX_BATCH_SIZE} rows per request")
        for i, row in enumerate(rows):
            if len(row) != num_features:
                raise ValueError(
                    f"Row {i} has {len(row)} features, model needs {num_features}"
                )
            for x in row:
                if math.isnan(x) or math.isinf(x):
                    raise ValueError(f"Row {i} has NaN or infinite value")


model_manager = ModelManager()