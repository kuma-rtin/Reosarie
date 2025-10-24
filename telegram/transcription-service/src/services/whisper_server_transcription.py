"""Transcription service using remote Whisper server."""

import re
import io
from typing import Optional

import numpy as np
import requests
import soundfile as sf

from src.config import logger, ServiceConfig
from src.core.interfaces import ITranscriptionService, IDictionaryRepository


class WhisperServerTranscriptionService(ITranscriptionService):
    """Transcription service that calls a remote Whisper server (whisper.cpp)."""

    def __init__(
        self,
        config: ServiceConfig,
        dictionary_repo: IDictionaryRepository,
        whisper_server_url: Optional[str] = None,
    ):
        """
        Initialize the transcription service.

        Args:
            config: Service configuration
            dictionary_repo: Dictionary repository for dialect lookups
            whisper_server_url: URL of the whisper-server (e.g., http://whisper-server:8080)
        """
        self.config = config
        self.dictionary_repo = dictionary_repo
        self.whisper_server_url = whisper_server_url or "http://whisper-server:8080"
        self.inference_endpoint = f"{self.whisper_server_url}/inference"

        logger.info(
            f"Initialized WhisperServerTranscriptionService with server: {self.whisper_server_url}"
        )
        self._verify_server_connection()

    def _verify_server_connection(self) -> None:
        """Verify that the whisper server is reachable."""
        try:
            response = requests.get(self.whisper_server_url, timeout=5)
            logger.info(f"Whisper server is reachable (status: {response.status_code})")
        except requests.RequestException as e:
            logger.warning(
                f"Could not reach whisper server at {self.whisper_server_url}: {e}"
            )
            logger.warning(
                "Transcription requests will fail until the server is available"
            )

    async def transcribe(self, audio_data: np.ndarray, sample_rate: int) -> str:
        """
        Transcribe audio data by calling the remote Whisper server.

        Args:
            audio_data: Audio samples as numpy array
            sample_rate: Sample rate of the audio

        Returns:
            Corrected transcription text
        """
        # Step 1: Convert audio to WAV format for the server
        audio_bytes = self._convert_to_wav(audio_data, sample_rate)

        # Step 2: Call whisper server
        transcription = self._call_whisper_server(audio_bytes)

        # Step 3: Post-processing and corrections
        corrected_text = self._apply_corrections(transcription)

        return corrected_text

    def _convert_to_wav(self, audio_data: np.ndarray, sample_rate: int) -> bytes:
        """
        Convert audio numpy array to WAV bytes.

        Args:
            audio_data: Audio samples as numpy array
            sample_rate: Sample rate of the audio

        Returns:
            WAV file as bytes
        """
        # Create in-memory buffer
        buffer = io.BytesIO()

        # Write WAV file to buffer
        sf.write(buffer, audio_data, sample_rate, format="WAV")

        # Get bytes
        buffer.seek(0)
        return buffer.read()

    def _call_whisper_server(self, audio_bytes: bytes) -> str:
        """
        Call the whisper-server /inference endpoint.

        Args:
            audio_bytes: Audio file as bytes (WAV format)

        Returns:
            Transcription text

        Raises:
            RuntimeError: If the server request fails
        """
        try:
            files = {"file": ("audio.wav", audio_bytes, "audio/wav")}
            data = {
                "temperature": "0.0",
                "temperature_inc": "0.2",
                "response_format": "json",
            }

            logger.debug(f"Calling whisper server at {self.inference_endpoint}")
            response = requests.post(
                self.inference_endpoint,
                files=files,
                data=data,
                timeout=60,  # Allow up to 60 seconds for transcription
            )
            response.raise_for_status()

            # Parse response
            result = response.json()
            transcription = result.get("text", "")

            if not transcription:
                logger.warning("Whisper server returned empty transcription")

            logger.debug(f"Received transcription: {transcription[:100]}...")
            return transcription

        except requests.Timeout:
            logger.error("Whisper server request timed out")
            raise RuntimeError("Transcription request timed out")
        except requests.RequestException as e:
            logger.error(f"Whisper server request failed: {e}")
            raise RuntimeError(f"Failed to transcribe audio: {e}")
        except (KeyError, ValueError) as e:
            logger.error(f"Failed to parse whisper server response: {e}")
            raise RuntimeError(f"Invalid response from whisper server: {e}")

    def _apply_corrections(self, text: str) -> str:
        """
        Apply dictionary-based corrections to transcribed text.

        Args:
            text: Original transcription

        Returns:
            Corrected text
        """
        # Tokenize text
        words = self._tokenize(text)

        # Look up potential corrections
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

        return corrected_text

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

    def shutdown(self) -> None:
        """Shutdown the service (no-op for HTTP client)."""
        logger.info("Shutting down WhisperServerTranscriptionService...")
        # No cleanup needed for HTTP client
