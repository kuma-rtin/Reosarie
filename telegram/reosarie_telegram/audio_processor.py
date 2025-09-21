"""Audio processing utilities."""

from pathlib import Path

import numpy as np
import librosa
from pydub import AudioSegment

from .logging_config import logger
from .interfaces import IAudioProcessor
from .config import BotConfig


class WhisperAudioProcessor(IAudioProcessor):
    """Audio processor optimized for Whisper model requirements."""

    def __init__(self, config: BotConfig):
        """
        Initialize the audio processor.

        Args:
            config: Bot configuration
        """
        self.config = config
        self.target_sample_rate = config.sample_rate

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
            # Convert to WAV if necessary
            if file_path.suffix.lower() not in ['.wav', '.flac']:
                file_path = await self._convert_to_wav(file_path)

            # Load and resample audio
            audio, sr = librosa.load(
                file_path,
                sr=self.target_sample_rate,
                mono=True
            )

            # Normalize audio
            audio = self._normalize_audio(audio)

            # Remove silence
            audio = self._trim_silence(audio)
            
            return audio

        except Exception as e:
            logger.error(f"Error processing audio: {e}")
            raise ValueError(f"Failed to process audio: {e}")

    async def validate_audio(self, file_path: Path) -> bool:
        """
        Validate if audio file meets requirements.

        Args:
            file_path: Path to the audio file

        Returns:
            True if valid, False otherwise
        """
        try:
            # Check file size
            if file_path.stat().st_size > self.config.max_file_isze * 1024 * 1024: # Max size in MB
                logger.warning("Audio file too large")
                return False

            # Check duration
            duration = librosa.get_duration(path=file_path)
            if duration > self.config.max_audio_duration:
                logger.warning(f"Audio duration {duration}s exceeds limit")
                return False

            return True

        except Exception as e:
            logger.error(f"Error validating audio: {e}")
            return False

    async def _convert_to_wav(self, file_path: Path) -> Path:
        """Convert audio file to WAV format."""
        output_path = file_path.with_suffix('.wav')

        audio = AudioSegment.from_file(file_path)
        audio = audio.set_channels(1)  # Convert to mono
        audio = audio.set_frame_rate(self.target_sample_rate)
        audio.export(output_path, format='wav')

        return output_path

    def _normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """Normalize audio to [-1, 1] range."""
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            return audio / max_val
        return audio

    def _trim_silence(self, audio: np.ndarray, top_db: int = 20) -> np.ndarray:
        """Remove silence from beginning and end of audio."""
        trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
        return trimmed
