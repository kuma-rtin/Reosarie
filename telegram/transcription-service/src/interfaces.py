"""Abstract interfaces for dependency injection and testability."""

from abc import ABC, abstractmethod
from typing import Dict, Optional, List
import numpy as np
from pathlib import Path


class ITranscriptionService(ABC):
    """Interface for transcription services."""

    @abstractmethod
    async def transcribe(self, audio_data: np.ndarray, sample_rate: int) -> str:
        """Transcribe audio data to text."""
        pass


class IDictionaryRepository(ABC):
    """Interface for dialect dictionary operations."""

    @abstractmethod
    async def lookup(self, word: str) -> Optional[str]:
        """Look up a word in the dialect dictionary."""
        pass

    @abstractmethod
    async def bulk_lookup(self, words: List[str]) -> Dict[str, str]:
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
