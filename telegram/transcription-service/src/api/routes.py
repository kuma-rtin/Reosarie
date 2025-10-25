"""API routes for the transcription service."""

import time
from typing import Callable

from fastapi import APIRouter, UploadFile, HTTPException, Depends
from fastapi.responses import JSONResponse

from src.config import ServiceConfig, logger
from src.core.interfaces import ITranscriptionService, IFileUploadService
from src.utils.audio_processor import WhisperAudioProcessor

from .schemas import HealthResponse, ModelInfoResponse


def create_router(
    get_config: Callable[[], ServiceConfig],
    get_transcription_service: Callable[[], ITranscriptionService],
    get_audio_processor: Callable[[], WhisperAudioProcessor],
    get_file_service: Callable[[], IFileUploadService],
) -> APIRouter:
    """
    Create the API router with dependency injection.

    This factory function receives the dependency providers and creates
    routes that use them with FastAPI's Depends() system.

    Args:
        get_config: Dependency function to get service configuration
        get_transcription_service: Dependency function to get transcription service
        get_audio_processor: Dependency function to get audio processor
        get_file_service: Dependency function to get file upload service

    Returns:
        Configured APIRouter with all endpoints
    """
    router = APIRouter()

    @router.get("/health", response_model=HealthResponse)
    def health_check():
        """Health check endpoint."""
        return {"status": "healthy"}

    @router.get("/model", response_model=ModelInfoResponse)
    def get_model_info(
        config: ServiceConfig = Depends(get_config),
    ):
        """Get information about the loaded model."""
        response = {
            "language": config.language,
            "sample_rate": config.sample_rate,
        }

        if config.transcription_service_type.lower() == "remote":
            response["service_type"] = "remote"
            response["whisper_server_url"] = config.whisper_server_url
        else:
            response["service_type"] = "local"
            response["model"] = config.model_name
            response["adapter"] = config.adapter_name

        return response

    @router.post("/transcribe")
    async def transcribe_audio(
        file: UploadFile,
        config: ServiceConfig = Depends(get_config),
        transcription_service: ITranscriptionService = Depends(
            get_transcription_service
        ),
        audio_processor: WhisperAudioProcessor = Depends(get_audio_processor),
        file_service: IFileUploadService = Depends(get_file_service),
    ):
        """
        Transcribe an audio file.

        Args:
            file: Audio file to transcribe
            config: Service configuration (injected)
            transcription_service: Transcription service (injected)
            audio_processor: Audio processor (injected)
            file_service: File upload service (injected)

        Returns:
            JSON response with transcription result
        """
        start_time = time.time()
        temp_file_path = None

        try:
            # Validate file
            if not file.filename:
                raise HTTPException(status_code=400, detail="No filename provided")

            # Save uploaded file using the file service
            temp_file_path = await file_service.save_file(file, prefix="upload")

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
            result = await transcription_service.transcribe(
                audio_data, config.sample_rate
            )

            processing_time = time.time() - start_time

            logger.info(f"Transcription completed in {processing_time:.2f}s")

            response_data = {
                "success": True,
                "transcription": result.text,
                "original_transcription": result.original_text,
                "corrections": result.corrections,
                "processing_time": processing_time,
                "service_type": config.transcription_service_type,
            }

            # Add model info for local service
            if config.transcription_service_type.lower() == "local":
                response_data["model"] = config.model_name

            return JSONResponse(
                status_code=200,
                content=response_data,
            )

        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Error during transcription: {e}")
            raise HTTPException(
                status_code=500, detail=f"Transcription failed: {str(e)}"
            )
        finally:
            # Clean up temporary file using the file service
            if temp_file_path:
                file_service.delete_file(temp_file_path)

    return router
