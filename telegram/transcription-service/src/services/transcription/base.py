from abc import ABC, abstractmethod
import re

import numpy as np

from src.config import logger
from core.interfaces import IDictionaryRepository, ITranscriptionService
from core.models import TranscriptionResult


class TranscriptionService(ITranscriptionService, ABC):
    """Base class for transcription services."""

    @property
    @abstractmethod
    def dictionary_repo(self) -> IDictionaryRepository:
        """Dictionary repository for dialect lookups."""
        pass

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

    def _apply_corrections(self, text: str) -> tuple[str, dict[str, str]]:
        """
        Apply dictionary-based corrections to transcribed text.

        Args:
            text: Original transcription

        Returns:
            Tuple of (corrected text, corrections dictionary)
        """
        # Tokenize text
        words = self._tokenize(text)

        # Look up potential corrections
        # TODO this will not work properly yet, as Whisper will likely
        # not transcribe dialectal expressions such as 'luogo' or
        # 'güxlo' but instead output gibberish.
        try:
            corrections = self.dictionary_repo.bulk_lookup(words)
        except Exception as e:
            logger.warning(f"Dictionary lookup failed: {e}, returning original text")
            corrections = {}

        # Apply corrections
        corrected_text = text
        for dialect_word, standard_word in corrections.items():
            pattern = r"\b" + re.escape(dialect_word) + r"\b"
            corrected_text = re.sub(
                pattern, standard_word, corrected_text, flags=re.IGNORECASE
            )

        # Apply additional post-processing rules
        corrected_text = self._apply_post_processing_rules(corrected_text)

        return corrected_text, corrections

    def _tokenize(self, text: str) -> list[str]:
        """Tokenize text into words."""
        # Remove punctuation for lookup
        words = re.findall(r"\b\w+\b", text.lower())
        return words

    def _apply_post_processing_rules(self, text: str) -> str:
        """
        Apply rule-based post-processing to improve text quality.

        Args:
            text: Input text

        Returns:
            Processed text
        """
        # Capitalize first letter of sentences
        text = ". ".join(s.capitalize() for s in text.split(". "))

        # Fix common German-specific issues
        text = self._fix_german_spelling(text)

        # Remove duplicate spaces
        text = re.sub(r"\s+", " ", text)

        return text.strip()

    def _fix_german_spelling(self, text: str) -> str:
        """Apply German-specific spelling corrections."""
        # TODO add spelling corrections
        return text
