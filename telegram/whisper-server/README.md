# Whisper Server

This directory contains a whisper.cpp server for running Whisper models with custom PEFT adapters. The server automatically downloads, merges, and converts Hugging Face models and adapters to the ggml format during the Docker build process.

## Features

- 🚀 **Automatic model conversion**: Downloads base models and PEFT adapters from Hugging Face
- 🔄 **Multi-stage Docker build**: Efficient image size with separate build and runtime stages
- ⚙️ **Configurable**: Easy model/adapter configuration via Docker Compose build args
- 🧹 **Clean builds**: Automatic cleanup of intermediate files during conversion

## Quick Start

### Using Docker Compose (Recommended)

The easiest way to run the whisper server is using Docker Compose from the project root:

```bash
# Build and start all services (including the whisper server)
docker compose up --build

# Or start in detached mode
docker compose up --build -d
```

The server will be available at `http://localhost:8080`.

_Note: The docker compose specifies `platform: linux/arm64` for Apple Silicon compatibility. If you're using a different architecture, you may need to adjust or remove this line._

### Using Docker directly

To build and run only the whisper server:

```bash
# Build the image
docker build -t whisper-server .

# Run the container
docker run -p 8080:8080 whisper-server
```

## Configuration

### Changing the Model or Adapter

Edit the build arguments in `docker-compose.yml`:

```yaml
whisper-server:
  build:
    context: ./model-server
    dockerfile: Dockerfile
    args:
      - BASE_MODEL=openai/whisper-base        # Change to whisper-small, whisper-medium, etc.
      - ADAPTER_NAME=kuma-rtin/whisper_swissdial-spc  # Your adapter from Hugging Face (needs to be compatible with the base model)
      - MODEL_OUTPUT_NAME=whisper_swissdial-spc       # Output filename (without .ggml extension)
```

### Server Configuration

The server is configured with the following default settings:
- Port: `8080`
- Language: `de` (German)
- GPU: Disabled (`--no-gpu`)
- Flash Attention: Disabled (`--no-flash-attn`)

To modify these settings, edit the `CMD` in the `Dockerfile`.

## Manual Model Conversion

If you want to convert a model manually without Docker:

```bash
python convert_adapter_to_ggml.py \
    --model-name openai/whisper-base \
    --adapter-name kuma-rtin/whisper_swissdial-spc \
    --save-dir ./models/whisper_base_swissdial-spc \
    --model-output-name whisper_swissdial-spc \
    --conversion-utils-dir ./model_conversion_utils/ \
    --cleanup
```

### Script Arguments

- `--model-name`: Base Whisper model from Hugging Face
- `--adapter-name`: PEFT adapter from Hugging Face
- `--save-dir`: Directory to save the converted model
- `--model-output-name`: Subdirectory for the merged HuggingFace model and the name of the final ggml file
- `--conversion-utils-dir`: Directory for conversion utility scripts
- `--cleanup`: Remove intermediate files after conversion (keeps only the .ggml file)

## Testing the Server

### Using Python

```python
import requests

SERVER_URL = "http://localhost:8080"

# Path to your audio file
audio_file_path = "path/to/your/audio/file.wav"

# Open the file and send the request
with open(audio_file_path, "rb") as audio_file:
    files = {"file": audio_file}
    data = {
        "temperature": "0.0",
        "temperature_inc": "0.2",
        "response_format": "json",
    }

    response = requests.post(f"{SERVER_URL}/inference", files=files, data=data)

print(response.status_code)
print(response.json())
```

### Using curl

```bash
curl http://localhost:8080/inference \
  -H "Content-Type: multipart/form-data" \
  -F file="@path/to/your/audio/file.wav" \
  -F temperature="0.0" \
  -F temperature_inc="0.2" \
  -F response_format="json"
```

## Development

For development with a local model (no rebuild required):

```bash
# Use the development docker-compose override
docker compose -f docker-compose.yml -f docker-compose.dev.yml up

# This mounts your local model file from:
# ./model-server/models/whisper_base_swissdial-spc/whisper_swissdial-spc.ggml
```

The development setup uses `Dockerfile.develop` which expects a pre-converted model to be mounted as a volume.

## Architecture

The Dockerfile uses a multi-stage build:

1. **Stage 1 (model-builder)**: Python 3.12 environment
   - Installs dependencies (transformers, peft, torch, etc.)
   - Downloads base model and adapter from Hugging Face
   - Merges the adapter with the base model
   - Converts to ggml format using whisper.cpp conversion tools
   - Cleans up intermediate files

2. **Stage 2 (whisper-server)**: Ubuntu 22.04 environment
   - Builds whisper.cpp with server support
   - Copies only the final .ggml model from Stage 1
   - Runs the whisper server

This approach keeps the final image size minimal by excluding Python dependencies and intermediate files. We do not use the official whisper.cpp Docker images to maintain control over the build process and ensure ARM64 compatibility.

## Requirements

- Docker
- Docker Compose (optional, but recommended)
- For manual conversion: Python 3.12+ with dependencies listed in the conversion script (also in the uv.lock file and 
pyproject.toml).

## Troubleshooting

### Server starts but transcription fails

- Check the server logs: `docker logs whisper-server`
- Verify the audio file format is supported. The whisper.cpp server only supports WAV files.
- Ensure the language setting matches your audio

### ARM64 compatibility issues

This server is specifically built for ARM64 (Apple Silicon). For other architectures, you may need to:
- Remove or modify the `platform: linux/arm64` setting
- Use official whisper.cpp Docker images if available for your platform

## References

- [whisper.cpp](https://github.com/ggml-org/whisper.cpp)
- [OpenAI Whisper](https://github.com/openai/whisper)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [PEFT (Parameter-Efficient Fine-Tuning)](https://huggingface.co/docs/peft)
