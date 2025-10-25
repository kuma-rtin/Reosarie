"""Data models for the Telegram bot."""

from dataclasses import dataclass
from typing import Any, Dict, Optional
from datetime import datetime
from enum import Enum


class ProcessingStatus(Enum):
    """Status of audio processing."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class AudioMetadata:
    """Metadata for audio files."""

    file_id: str
    user_id: int
    duration: Optional[int]
    file_size: int
    mime_type: Optional[str]
    timestamp: datetime | None = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()


@dataclass
class TelegramMessage:
    message_id: int
    chat_id: int
    user_id: int
    text: str
    audio_file: str | None = None


@dataclass
class TranscriptionResponse:
    transcription: str
    success: bool
    confidence: Optional[float] = None
    processing_time: Optional[float] = None
    timestamp: Optional[datetime] = None
    error: Optional[str] = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TranscriptionResponse":
        return cls(
            transcription=data["transcription"],
            success=data["success"],
            confidence=data.get("confidence", None),
            error=data.get("error", None),
        )
