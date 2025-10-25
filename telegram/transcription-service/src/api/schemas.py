"""API response schemas."""

from pydantic import BaseModel, Field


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
    transcription: str = Field(..., description="Final corrected transcription text")
    original_transcription: str = Field(
        ..., description="Original transcription before corrections"
    )
    corrections: dict[str, str] = Field(
        default_factory=dict, description="Dictionary of applied corrections"
    )
    processing_time: float = Field(..., description="Processing time in seconds")
    service_type: str = Field(..., description="Type of transcription service used")
    model: str | None = Field(None, description="Model name (for local service)")
