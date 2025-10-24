"""FastAPI application for the transcription service."""

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI

from src.config import ServiceConfig, logger, setup_logging
from src.services.dictionary import JsonDictionaryRepository
from src.services.file import FileUploadService
from src.services.transcription import (
    LocalWhisperTranscriptionService,
    PeftWhisperTranscriptionService,
)
from src.services.whisper_server_transcription import WhisperServerTranscriptionService
from src.core.interfaces import ITranscriptionService
from src.utils.audio_processor import WhisperAudioProcessor


# Global instances - initialized once during lifespan startup
_config: Optional[ServiceConfig] = None
_transcription_service: Optional[ITranscriptionService] = None
_audio_processor: Optional[WhisperAudioProcessor] = None
_dictionary_repo: Optional[JsonDictionaryRepository] = None
_file_service: Optional[FileUploadService] = None


# Dependency functions for FastAPI
def get_config() -> ServiceConfig:
    """
    FastAPI dependency to get the service configuration.

    Returns the configuration initialized during app startup.
    Raises RuntimeError if called before initialization.
    """
    if _config is None:
        raise RuntimeError("Service not initialized")
    return _config


def get_transcription_service() -> ITranscriptionService:
    """
    FastAPI dependency to get the transcription service.

    Returns the transcription service (with loaded Whisper model or remote server)
    initialized during app startup.
    """
    if _transcription_service is None:
        raise RuntimeError("Service not initialized")
    return _transcription_service


def get_audio_processor() -> WhisperAudioProcessor:
    """
    FastAPI dependency to get the audio processor.

    Returns the audio processor initialized during app startup.
    """
    if _audio_processor is None:
        raise RuntimeError("Service not initialized")
    return _audio_processor


def get_file_service() -> FileUploadService:
    """
    FastAPI dependency to get the file upload service.

    Returns the file service initialized during app startup.
    """
    if _file_service is None:
        raise RuntimeError("Service not initialized")
    return _file_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage application lifespan events.

    This ensures all services (including the Whisper model) are initialized
    exactly once during startup and cleaned up during shutdown.
    """
    global \
        _config, \
        _transcription_service, \
        _audio_processor, \
        _dictionary_repo, \
        _file_service

    # Startup - Initialize services once
    logger.info("Starting transcription service...")

    # Load configuration
    _config = ServiceConfig()  # type: ignore
    setup_logging(_config)

    # Create necessary directories
    _config.logs_dir.mkdir(exist_ok=True)

    # Initialize file upload service
    _file_service = FileUploadService(_config.temp_dir)
    _file_service.initialize()

    # Initialize dictionary repository
    _dictionary_repo = JsonDictionaryRepository(_config.dictionary_path)
    _dictionary_repo.initialize()

    # Initialize audio processor
    _audio_processor = WhisperAudioProcessor(_config)

    # Initialize transcription service based on configuration
    service_type = _config.transcription_service_type.lower()

    if service_type == "remote":
        logger.info("Using remote Whisper server for transcription")
        logger.info(f"Whisper server URL: {_config.whisper_server_url}")
        _transcription_service = WhisperServerTranscriptionService(
            _config, _dictionary_repo, _config.whisper_server_url
        )
    elif service_type == "local":
        logger.info(
            f"Using local Whisper model for transcription: {_config.model_name}"
        )
        if _config.adapter_name:
            logger.info(f"Using adapter: {_config.adapter_name}")
            _transcription_service = PeftWhisperTranscriptionService(
                _config, _dictionary_repo
            )
        else:
            logger.info(f"No adapter specified, using base model: {_config.model_name}")
            _transcription_service = LocalWhisperTranscriptionService(
                _config, _dictionary_repo
            )
    else:
        raise ValueError(
            f"Invalid transcription service type: {service_type}. "
            f"Must be 'local' or 'remote'"
        )

    logger.info("Transcription service ready")

    yield

    # Shutdown - Cleanup explicitly
    logger.info("Shutting down service and audio processor...")

    if _transcription_service is not None:
        _transcription_service.shutdown()

    if _audio_processor is not None:
        _audio_processor.shutdown()

    logger.info("Shutdown complete")


def create_app() -> FastAPI:
    """
    Create and configure the FastAPI application.

    The lifespan context manager ensures the Whisper model and all services
    are initialized once at startup and remain in memory for the lifetime
    of the application.
    """
    # Import here to avoid circular dependency
    from .routes import create_router

    app = FastAPI(
        title="Transcription Service",
        description="German dialect audio transcription service using Whisper",
        version="0.1.0",
        lifespan=lifespan,
    )

    # Create and include router with dependency functions
    router = create_router(
        get_config=get_config,
        get_transcription_service=get_transcription_service,
        get_audio_processor=get_audio_processor,
        get_file_service=get_file_service,
    )
    app.include_router(router)

    return app


# Create the application instance
# The lifespan manager will initialize services when the app starts
app = create_app()
