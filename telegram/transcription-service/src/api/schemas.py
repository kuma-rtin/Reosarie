"""API response schemas."""

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Health check response."""

    status: str


class ModelInfoResponse(BaseModel):
    """Model information response."""

    model: str
    language: str
    sample_rate: int


class TranscriptionResponse(BaseModel):
    """Transcription result response."""

    success: bool
    transcription: str
    processing_time: float
    model: str
