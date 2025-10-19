# Transcription Service

This service provides audio transcription capabilities using OpenAI's Whisper model with German dialect correction support.

## Features

- Audio transcription using Whisper (or Whisper with a PEFT adapter)
- FastAPI-based REST API
- Docker containerization
- German dialect word correction (to be implemented properly later)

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
  "adapter": "peft/adapter-name",  # or null if no adapter is used
  "language": "de",
  "sample_rate": 16000
}
```

## Environment Variables

- `HF_TOKEN`: HuggingFace API token (required)
- `MODEL_NAME`: Whisper model to use (default: openai/whisper-base)
- `ADAPTER_NAME`: PEFT adapter model to use (optional)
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

- `src/main.py`: Application entry point
- `src/models.py`: Data models
- `src/interfaces.py`: Service interfaces
- `src/api/routes.py`: FastAPI endpoints
- `src/api/schemas.py`: API request/response schemas
- `src/services/transcription.py`: Whisper-based transcription logic
- `src/services/dictionary.py`: Dictionary repository for dialect corrections
- `src/services/file.py`: File upload and management
- `src/config/config.py`: Configuration management
- `src/config/logging.py`: Logging setup
- `src/utils/`: Audio preprocessing, validation, and other utilities
