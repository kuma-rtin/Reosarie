"""API response schemas."""

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Health check response."""

    status: str


class ModelInfoResponse(BaseModel):
    """Model information response."""

    service_type: str
    language: str
    sample_rate: int
    model: str | None = None
    adapter: str | None = None
    whisper_server_url: str | None = None


class TranscriptionResponse(BaseModel):
    """Transcription result response."""

    success: bool
    transcription: str
    processing_time: float
    model: str
