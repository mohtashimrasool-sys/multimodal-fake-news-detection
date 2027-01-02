from typing import Dict, Optional

from pydantic import BaseModel, Field


class RootResponse(BaseModel):
    status: str = Field(examples=["running"])
    message: str = Field(examples=["Fake News Detection API"])


class HealthResponse(BaseModel):
    calibrated_news: bool = False
    news_revision: bool = False
    external_adapter: bool = False
    status: str = Field(examples=["healthy"])
    model_loaded: bool
    variant: Optional[str] = None
    device: str
    architecture: str
    num_classes: int
    detail: Optional[str] = None   # explains why the model is not loaded


class PredictionResponse(BaseModel):
    predicted_class: int
    class_name: str
    confidence: float
    low_confidence: bool
    warning_threshold: float
    variant: str
    ignored_prefix: str = ""
    explanation: Optional[dict] = None
    text_truncated: bool
    history_saved: bool
    class_probabilities: Dict[str, float]


class ErrorResponse(BaseModel):
    detail: str
