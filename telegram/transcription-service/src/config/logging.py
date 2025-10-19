"""Centralized logging configuration using loguru."""

import sys

from loguru import logger

from .config import ServiceConfig


def setup_logging(config: ServiceConfig) -> None:
    """Configure loguru logging for the application."""
    # Remove default handler
    logger.remove()

    # Add console handler
    logger.add(
        sys.stderr,
        level=config.log_level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        colorize=True,
    )

    # Add file handler
    log_file = config.logs_dir / "service.log"
    config.logs_dir.mkdir(exist_ok=True)

    logger.add(
        log_file,
        level=config.log_level,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        rotation=config.log_rotation,
        retention=config.log_retention,
        compression=config.log_compression,
    )


# Export the logger for easy importing
__all__ = ["logger", "setup_logging"]
