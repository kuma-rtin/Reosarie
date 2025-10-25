"""Data models and types for the application."""

from dataclasses import dataclass
from typing import Optional
from datetime import datetime
from enum import Enum


class ProcessingStatus(Enum):
    """Status of audio processing."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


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
