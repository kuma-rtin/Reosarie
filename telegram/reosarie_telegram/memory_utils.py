"""Memory monitoring utilities for the Reosarie Telegram bot."""

import torch
import psutil
from .logging_config import logger


def log_memory_usage() -> None:
    """Log current CPU and GPU memory usage."""
    # Log CPU memory usage
    cpu_memory = psutil.virtual_memory()
    cpu_usage_gb = cpu_memory.used / (1024**3)
    cpu_total_gb = cpu_memory.total / (1024**3)
    logger.info(
        f"CPU Memory: {cpu_usage_gb:.2f}GB / {cpu_total_gb:.2f}GB ({cpu_memory.percent:.1f}%)"
    )

    # Log GPU memory usage if available
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.memory_allocated() / (1024**3)
        gpu_reserved = torch.cuda.memory_reserved() / (1024**3)
        logger.info(
            f"GPU Memory: {gpu_memory:.2f}GB allocated, {gpu_reserved:.2f}GB reserved"
        )
    else:
        logger.info("GPU Memory: CUDA not available")
