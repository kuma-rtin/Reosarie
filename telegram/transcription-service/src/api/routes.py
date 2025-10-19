"""API routes for the transcription service."""

import time
from typing import Callable

from fastapi import APIRouter, UploadFile, HTTPException, Depends
from fastapi.responses import JSONResponse

from src.config import ServiceConfig
from src.logging_config import logger
from src.transcription_service import WhisperTranscriptionService
from src.audio_processor import WhisperAudioProcessor

from .schemas import HealthResponse, ModelInfoResponse


def create_router(
    get_config: Callable[[], ServiceConfig],
    get_transcription_service: Callable[[], WhisperTranscriptionService],
    get_audio_processor: Callable[[], WhisperAudioProcessor],
) -> APIRouter:
    """
    Create the API router with dependency injection.

    This factory function receives the dependency providers and creates
    routes that use them properly with FastAPI's Depends() system.

    Args:
        get_config: Dependency function to get service configuration
        get_transcription_service: Dependency function to get transcription service
        get_audio_processor: Dependency function to get audio processor

    Returns:
        Configured APIRouter with all endpoints
    """
    router = APIRouter()

    @router.get("/health", response_model=HealthResponse)
    async def health_check():
        """Health check endpoint."""
        return {"status": "healthy"}

    @router.get("/model", response_model=ModelInfoResponse)
    async def get_model_info(
        config: ServiceConfig = Depends(get_config),
    ):
        """Get information about the loaded model."""
        return {
            "model": config.model_name,
            "language": config.language,
            "sample_rate": config.sample_rate,
        }

    @router.post("/transcribe")
    async def transcribe_audio(
        file: UploadFile,
        config: ServiceConfig = Depends(get_config),
        transcription_service: WhisperTranscriptionService = Depends(
            get_transcription_service
        ),
        audio_processor: WhisperAudioProcessor = Depends(get_audio_processor),
    ):
        """
        Transcribe an audio file.

        Args:
            file: Audio file to transcribe
            config: Service configuration (injected)
            transcription_service: Transcription service (injected)
            audio_processor: Audio processor (injected)

        Returns:
            JSON response with transcription result
        """
        start_time = time.time()
        temp_file_path = None

        try:
            # Validate file
            if not file.filename:
                raise HTTPException(status_code=400, detail="No filename provided")

            # Save uploaded file temporarily
            temp_file_path = (
                config.temp_dir / f"upload_{int(time.time())}_{file.filename}"
            )

            with open(temp_file_path, "wb") as buffer:
                content = await file.read()
                buffer.write(content)

            logger.info(f"Processing file: {file.filename}")

            # Validate audio file
            is_valid = await audio_processor.validate_audio(temp_file_path)
            if not is_valid:
                raise HTTPException(
                    status_code=400,
                    detail="Audio file does not meet requirements (check size and duration)",
                )

            # Process audio
            audio_data = await audio_processor.process_audio_file(temp_file_path)

            # Transcribe
            transcription = await transcription_service.transcribe(
                audio_data, config.sample_rate
            )

            processing_time = time.time() - start_time

            logger.info(f"Transcription completed in {processing_time:.2f}s")

            return JSONResponse(
                status_code=200,
                content={
                    "success": True,
                    "transcription": transcription,
                    "processing_time": processing_time,
                    "model": config.model_name,
                },
            )

        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Error during transcription: {e}")
            raise HTTPException(
                status_code=500, detail=f"Transcription failed: {str(e)}"
            )
        finally:
            # Clean up temporary file
            if temp_file_path and temp_file_path.exists():
                try:
                    temp_file_path.unlink()
                except Exception as e:
                    logger.warning(f"Failed to delete temp file: {e}")

    return router
