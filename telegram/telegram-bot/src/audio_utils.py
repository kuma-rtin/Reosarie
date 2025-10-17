"""Audio processing utilities for Telegram Dialect Bot."""

from pathlib import Path

import numpy as np
import librosa
from pydub import AudioSegment

from .logging_config import logger
from .config import cfg


def validate_audio(file_path: Path) -> bool:
    """
    Validate if audio file meets requirements.

    Args:
        file_path: Path to the audio file

    Returns:
        True if valid, False otherwise
    """
    try:
        # Check file size
        if file_path.stat().st_size > cfg.max_file_size * 1024 * 1024:  # Max size in MB
            logger.warning("Audio file too large")
            return False

        # Check duration
        duration = librosa.get_duration(path=file_path)
        if duration > cfg.max_audio_duration:
            logger.warning(f"Audio duration {duration}s exceeds limit")
            return False

        return True

    except Exception as e:
        logger.error(f"Error validating audio: {e}")
        return False


def convert_to_wav(file_path: Path) -> Path:
    """Convert audio file to WAV format."""
    output_path = file_path.with_suffix(".wav")

    audio = AudioSegment.from_file(file_path)
    audio = audio.set_channels(1)  # Convert to mono
    audio = audio.set_frame_rate(cfg.target_sample_rate)
    audio.export(output_path, format="wav")

    return output_path


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """Normalize audio to [-1, 1] range."""
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        return audio / max_val
    return audio
