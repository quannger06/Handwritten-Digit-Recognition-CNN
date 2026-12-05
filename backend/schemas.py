"""Public prediction and health contracts for clients and OpenAPI."""

from typing import Literal

from pydantic import BaseModel, Field

Source = Literal["canvas", "upload"]


class Stages(BaseModel):
    original: str
    grayscale: str
    cropped: str
    final: str


class Prediction(BaseModel):
    prediction: int = Field(ge=0, le=9)
    confidence: float = Field(ge=0, le=1)
    probabilities: list[float] = Field(min_length=10, max_length=10)
    inference_time_ms: float = Field(ge=0)
    preprocessing_time_ms: float = Field(ge=0)
    low_confidence: bool
    previews: Stages
    id: int


class Health(BaseModel):
    model_ready: bool
    status: str
