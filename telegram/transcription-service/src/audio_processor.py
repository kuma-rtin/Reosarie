"""Audio processing utilities."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import librosa
from pydub import AudioSegment

from .logging_config import logger
from .interfaces import IAudioProcessor
from .config import ServiceConfig


class WhisperAudioProcessor(IAudioProcessor):
    """Audio processor optimized for Whisper model requirements."""

    def __init__(self, config: ServiceConfig):
        """
        Initialize the audio processor.

        Args:
            config: Service configuration
        """
        self.config = config
        self.target_sample_rate = config.sample_rate
        # Create thread pool for CPU-bound audio processing operations
        self._executor = ThreadPoolExecutor(max_workers=config.max_workers)

    async def process_audio_file(self, file_path: Path) -> np.ndarray:
        """
        Process audio file for Whisper transcription.

        Args:
            file_path: Path to the audio file

        Returns:
            Processed audio as numpy array

        Raises:
            ValueError: If audio processing fails
        """
        try:
            # Get event loop for running CPU-bound work in thread pool
            loop = asyncio.get_event_loop()

            # Convert to WAV if necessary (I/O bound, run in thread pool)
            if file_path.suffix.lower() not in [".wav", ".flac"]:
                file_path = await loop.run_in_executor(
                    self._executor, self._convert_to_wav_sync, file_path
                )

            # Load and process audio (CPU-bound, run in thread pool)
            audio = await loop.run_in_executor(
                self._executor, self._load_and_process_audio, file_path
            )

            return audio

        except Exception as e:
            logger.error(f"Error processing audio: {e}")
            raise ValueError(f"Failed to process audio: {e}")

    def _load_and_process_audio(self, file_path: Path) -> np.ndarray:
        """
        Load and process audio synchronously.
        Runs in thread pool to avoid blocking.

        Args:
            file_path: Path to the audio file

        Returns:
            Processed audio as numpy array
        """
        # Load and resample audio
        audio, sr = librosa.load(file_path, sr=self.target_sample_rate, mono=True)

        # Normalize audio
        audio = self._normalize_audio(audio)

        # Remove silence
        audio = self._trim_silence(audio)

        return audio

    async def validate_audio(self, file_path: Path) -> bool:
        """
        Validate if audio file meets requirements.

        Args:
            file_path: Path to the audio file

        Returns:
            True if valid, False otherwise
        """
        try:
            # Check file size (fast, can run in main thread)
            if (
                file_path.stat().st_size > self.config.max_file_size * 1024 * 1024
            ):  # Max size in MB
                logger.warning("Audio file too large")
                return False

            # Check duration (I/O bound, run in thread pool)
            loop = asyncio.get_event_loop()
            duration = await loop.run_in_executor(
                self._executor, self._get_audio_duration, file_path
            )

            if duration > self.config.max_audio_duration:
                logger.warning(f"Audio duration {duration}s exceeds limit")
                return False

            return True

        except Exception as e:
            logger.error(f"Error validating audio: {e}")
            return False

    def _get_audio_duration(self, file_path: Path) -> float:
        """
        Get audio duration synchronously.
        Runs in thread pool to avoid blocking.

        Args:
            file_path: Path to the audio file

        Returns:
            Duration in seconds
        """
        return librosa.get_duration(path=str(file_path))

    def _convert_to_wav_sync(self, file_path: Path) -> Path:
        """
        Convert audio file to WAV format.
        Synchronous method - runs in thread pool.

        Args:
            file_path: Path to the audio file

        Returns:
            Path to the converted WAV file
        """
        output_path = file_path.with_suffix(".wav")

        audio = AudioSegment.from_file(file_path)
        audio = audio.set_channels(1)  # Convert to mono
        audio = audio.set_frame_rate(self.target_sample_rate)
        audio.export(output_path, format="wav")

        return output_path

    def _normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """Normalize audio to [-1, 1] range."""
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            return audio / max_val
        return audio

    def _trim_silence(self, audio: np.ndarray, top_db: int = 20) -> np.ndarray:
        """Remove silence from beginning and end of audio."""
        # TODO this could be slow for long audio files
        trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
        return trimmed

    def shutdown(self) -> None:
        """
        Shutdown the service.

        Waits for active tasks to complete (up to 30 seconds)
        before forcing shutdown.
        """
        logger.info("Shutting down transcription service...")
        if hasattr(self, "_executor"):
            self._executor.shutdown(wait=True, cancel_futures=False)
            logger.info("Thread pool shutdown complete")

    def __del__(self):
        """Cleanup on deletion (backup safety mechanism)."""
        if hasattr(self, "_executor"):
            try:
                self._executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass  # Already shut down or in shutdown process
