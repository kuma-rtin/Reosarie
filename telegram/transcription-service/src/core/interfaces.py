"""Abstract interfaces for dependency injection and testability."""

from abc import ABC, abstractmethod
from typing import Optional
from pathlib import Path

from fastapi import UploadFile
import numpy as np

from .models import TranscriptionResult


class ITranscriptionService(ABC):
    """Interface for transcription services."""

    @abstractmethod
    async def transcribe(
        self, audio_data: np.ndarray, sample_rate: int
    ) -> TranscriptionResult:
        """Transcribe audio data to text."""
        pass

    @abstractmethod
    def shutdown(self) -> None:
        """Clean up resources used by the transcription service."""
        pass


class IDictionaryRepository(ABC):
    """Interface for dialect dictionary operations."""

    @abstractmethod
    def initialize(self) -> None:
        """Initialize the repository (load data, etc.)."""
        pass

    @abstractmethod
    def lookup(self, word: str) -> Optional[str]:
        """Look up a word in the dialect dictionary."""
        pass

    @abstractmethod
    def bulk_lookup(self, words: list[str]) -> dict[str, str]:
        """Look up multiple words at once."""
        pass


class IAudioProcessor(ABC):
    """Interface for audio processing operations."""

    @abstractmethod
    async def process_audio_file(self, file_path: Path) -> np.ndarray:
        """Process audio file and return numpy array."""
        pass

    @abstractmethod
    async def validate_audio(self, file_path: Path) -> bool:
        """Validate if audio file meets requirements."""
        pass

    @abstractmethod
    def shutdown(self) -> None:
        """Clean up resources used by the audio processor."""
        pass


class IFileUploadService(ABC):
    """Interface for file upload services."""

    @abstractmethod
    def initialize(self) -> None:
        """Initialize the temporary directory."""
        pass

    @abstractmethod
    async def save_file(self, file: UploadFile, prefix: str = "upload") -> Path:
        """Save uploaded file and return its path."""
        pass

    @abstractmethod
    def delete_file(self, file_path: Path) -> bool:
        """Delete a file that was previously saved."""
        pass

    @abstractmethod
    def cleanup_all(self, force: bool = False) -> bool:
        """Clean up all temporary files."""
        pass

    @abstractmethod
    def cleanup_old_files(self, max_age_hours: Optional[int] = None) -> int:
        """Clean up old files that were previously saved and are older than max_age_hours."""
        pass

    @abstractmethod
    def get_file_count(self) -> int:
        """Get the number of files currently in saved."""
        pass

    @abstractmethod
    def shutdown(self) -> None:
        """Clean up resources used by the file service."""
        pass
