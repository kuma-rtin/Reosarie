"""Main FastAPI application for the transcription service."""

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import uvicorn

from .config import ServiceConfig
from .logging_config import logger, setup_logging
from .repositories import JsonDictionaryRepository
from .transcription_service import WhisperTranscriptionService
from .audio_processor import WhisperAudioProcessor


# Global instances
config: ServiceConfig
transcription_service: WhisperTranscriptionService
audio_processor: WhisperAudioProcessor
dictionary_repo: JsonDictionaryRepository


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan events."""
    global config, transcription_service, audio_processor, dictionary_repo

    # Startup
    logger.info("Starting transcription service...")

    # Load configuration
    config = ServiceConfig()  # type: ignore
    setup_logging(config)

    # Create necessary directories
    config.temp_dir.mkdir(exist_ok=True)
    config.logs_dir.mkdir(exist_ok=True)

    # Initialize dictionary repository
    dictionary_repo = JsonDictionaryRepository(config.dictionary_path)
    await dictionary_repo.initialize()

    # Initialize audio processor
    audio_processor = WhisperAudioProcessor(config)

    # Initialize transcription service
    transcription_service = WhisperTranscriptionService(config, dictionary_repo)

    logger.info("Transcription service ready")

    yield

    # Shutdown
    logger.info("Shutting down transcription service...")


app = FastAPI(
    title="Transcription Service",
    description="German dialect audio transcription service using Whisper",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.get("/model")
async def get_model_info():
    """Get information about the loaded model."""
    return {
        "model": config.model_name,
        "language": config.language,
        "sample_rate": config.sample_rate,
    }


@app.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    """
    Transcribe an audio file.

    Args:
        file: Audio file to transcribe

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
        temp_file_path = config.temp_dir / f"upload_{int(time.time())}_{file.filename}"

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
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")
    finally:
        # Clean up temporary file
        if temp_file_path and temp_file_path.exists():
            try:
                temp_file_path.unlink()
            except Exception as e:
                logger.warning(f"Failed to delete temp file: {e}")


def main():
    """Run the service."""
    config = ServiceConfig()  # type: ignore
    uvicorn.run(
        "src.main:app",
        host=config.host,
        port=config.port,
        log_level=config.log_level.lower(),
    )


if __name__ == "__main__":
    main()
