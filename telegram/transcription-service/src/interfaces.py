"""Abstract interfaces for dependency injection and testability."""

from abc import ABC, abstractmethod
from typing import Optional
from pathlib import Path

import numpy as np


class ITranscriptionService(ABC):
    """Interface for transcription services."""

    @abstractmethod
    async def transcribe(self, audio_data: np.ndarray, sample_rate: int) -> str:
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
