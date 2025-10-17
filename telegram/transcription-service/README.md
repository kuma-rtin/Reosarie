# Transcription Service

This service provides audio transcription capabilities using OpenAI's Whisper model with German dialect correction support.

## Features

- Audio transcription using Whisper
- German dialect word correction
- FastAPI-based REST API
- Support for multiple audio formats
- Docker containerization

## API Endpoints

### POST /transcribe

Transcribe an audio file.

**Request:**
- Method: POST
- Content-Type: multipart/form-data
- Body: Audio file

**Response:**
```json
{
  "success": true,
  "transcription": "Transcribed text here",
  "processing_time": 1.23,
  "model": "openai/whisper-small"
}
```

### GET /health

Health check endpoint.

**Response:**
```json
{
  "status": "healthy"
}
```

### GET /model

Get information about the loaded model.

**Response:**
```json
{
  "model": "openai/whisper-small",
  "language": "de",
  "sample_rate": 16000
}
```

## Environment Variables

- `HF_TOKEN`: HuggingFace API token (required)
- `MODEL_NAME`: Whisper model to use (default: openai/whisper-small)
- `SAMPLE_RATE`: Audio sample rate (default: 16000)
- `LANGUAGE`: Target language (default: de)
- `MAX_FILE_SIZE`: Maximum file size in MB (default: 10)
- `MAX_AUDIO_DURATION`: Maximum audio duration in seconds (default: 300)
- `LOG_LEVEL`: Logging level (default: INFO)
- `HOST`: Server host (default: 0.0.0.0)
- `PORT`: Server port (default: 8000)

## Running with Docker

```bash
docker build -t transcription-service .
docker run -p 8000:8000 \
  -e HF_TOKEN=your_token_here \
  -v $(pwd)/data:/app/data \
  transcription-service
```

## Running Locally

```bash
# Install dependencies
uv pip install -e .

# Run the service
python -m src.main
```

## Development

The service is structured as follows:

- `src/main.py`: FastAPI application and endpoints
- `src/transcription_service.py`: Whisper-based transcription logic
- `src/audio_processor.py`: Audio preprocessing
- `src/repositories.py`: Dictionary repository for dialect corrections
- `src/config.py`: Configuration management
- `src/logging_config.py`: Logging setup
