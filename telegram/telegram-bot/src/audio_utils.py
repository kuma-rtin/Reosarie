"""Audio processing utilities for Telegram Dialect Bot."""

from pathlib import Path

import librosa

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
