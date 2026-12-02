from typing import List
from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    features: List[List[float]] = Field(..., min_length=1, max_length=100)


class PredictionItem(BaseModel):
    label: str
    confidence: float


class PredictResponse(BaseModel):
    model_version: str
    predictions: List[PredictionItem]


class VersionRegisterRequest(BaseModel):
    version: str
    description: str = Field(..., max_length=200)
    num_features: int = Field(..., gt=0, le=500)
    labels: List[str] = Field(..., min_length=2)