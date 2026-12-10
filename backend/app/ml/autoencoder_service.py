import logging
import threading
from abc import ABC, abstractmethod
from typing import List

from app.ml import model_registry
from app.ml.model_service import ModelManager

logger = logging.getLogger("ids.autoencoder")

DEFAULT_THRESHOLD = 0.5


class BaseAutoencoderService(ABC):
    """Interface every autoencoder must follow. API code only talks to this."""

    def __init__(self, version: str, num_features: int, threshold: float):
        self.version = version
        self.num_features = num_features
        self.threshold = threshold

    @abstractmethod
    def reconstruction_errors(self, rows: List[List[float]]) -> List[float]:
        ...


class PlaceholderAutoencoderService(BaseAutoencoderService):
    """Temporary autoencoder for the prototype.
    Replace with the real VAE service when Nancy's model is ready."""

    def reconstruction_errors(self, rows):
        return [sum(x * x for x in row) / max(len(row), 1) for row in rows]


def _build_service(version, num_features, threshold) -> BaseAutoencoderService:
    # Real VAE loading goes here later.
    return PlaceholderAutoencoderService(version, num_features, threshold)


class AutoencoderManager:
    def __init__(self):
        self._lock = threading.Lock()
        self._service = None

    def current(self) -> BaseAutoencoderService:
        with self._lock:
            version = model_registry.get_active_version()
            info = model_registry.get_version_info(version)
            num_features = info["num_features"]
            threshold = info.get("ae_threshold", DEFAULT_THRESHOLD)
            s = self._service
            if (
                s is None
                or s.version != version
                or s.num_features != num_features
                or s.threshold != threshold
            ):
                self._service = _build_service(version, num_features, threshold)
                logger.info("Loaded autoencoder for model version %s", version)
            return self._service

    def score(self, rows: List[List[float]]):
        service = self.current()
        ModelManager._validate(rows, service.num_features)
        errors = service.reconstruction_errors(rows)
        results = []
        for err in errors:
            results.append(
                {
                    "reconstruction_error": round(err, 6),
                    "anomaly_score": round(err / service.threshold, 4),
                    "is_anomaly": err > service.threshold,
                }
            )
        return service.version, service.threshold, results


autoencoder_manager = AutoencoderManager()