from typing import List, Optional
from pydantic import BaseModel, Field


class AutoencoderRequest(BaseModel):
    features: List[List[float]] = Field(..., min_length=1, max_length=100)


class AutoencoderItem(BaseModel):
    reconstruction_error: float
    anomaly_score: float
    is_anomaly: bool


class AutoencoderResponse(BaseModel):
    model_version: str
    threshold: float
    results: List[AutoencoderItem]


class LiveFlow(BaseModel):
    features: List[float] = Field(..., min_length=1, max_length=500)
    src_ip: Optional[str] = Field(None, max_length=45)
    dst_ip: Optional[str] = Field(None, max_length=45)
    src_port: Optional[int] = Field(None, ge=0, le=65535)
    dst_port: Optional[int] = Field(None, ge=0, le=65535)
    protocol: Optional[str] = Field(None, max_length=16)


class LiveIngestRequest(BaseModel):
    flows: List[LiveFlow] = Field(..., min_length=1, max_length=100)