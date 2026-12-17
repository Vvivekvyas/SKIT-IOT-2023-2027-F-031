from typing import List
from pydantic import BaseModel, Field


class CombinedRequest(BaseModel):
    features: List[List[float]] = Field(..., min_length=1, max_length=100)


class CombinedItem(BaseModel):
    label: str
    confidence: float
    reconstruction_error: float
    anomaly_score: float
    is_attack: bool
    is_anomaly: bool
    verdict: str
    severity: str


class CombinedResponse(BaseModel):
    model_version: str
    threshold: float
    results: List[CombinedItem]