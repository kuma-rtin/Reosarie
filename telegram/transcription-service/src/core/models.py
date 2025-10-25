"""Data models and types for the application."""

from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING
from datetime import datetime

if TYPE_CHECKING:
    from src.api.schemas import TranscriptionResponse


@dataclass
class TranscriptionResult:
    """Result of a transcription operation."""

    text: str
    original_text: str
    corrections: dict[str, str]
    confidence: Optional[float] = None
    processing_time: Optional[float] = None
    timestamp: datetime | None = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()

    def to_api_response(
        self, service_type: str, model: str | None = None
    ) -> "TranscriptionResponse":
        """
        Convert to API response schema.

        Args:
            service_type: Type of transcription service used
            model: Model name (for local service)

        Returns:
            TranscriptionResponse schema for API
        """
        from src.api.schemas import TranscriptionResponse

        return TranscriptionResponse(
            success=True,
            transcription=self.text,
            original_transcription=self.original_text,
            corrections=self.corrections,
            processing_time=self.processing_time or 0.0,
            service_type=service_type,
            model=model,
        )
