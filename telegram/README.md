# Telegram Dialect Transcription Bot

This project is a containerized setup for a Telegram bot that transcribes dialectal German speech to Standard German using Whisper and a customizable dialect dictionary. The architecture consists of three main components, each running in its own container:

1. **Telegram Bot**: Handles interactions with users on Telegram, receiving voice messages and sending transcription requests.
2. **Transcription Service**: Processes audio files and communicates with the transcription model to generate transcriptions.
3. **Transcription Model**: A HuggingFace TGI model that performs the actual transcription of audio data.

## Features

- **Voice Message Transcription**: Users can send voice messages to the bot and receive transcriptions in Standard German.
- **Audio File Support**: The bot supports various audio formats (MP3, WAV, OGG, etc.).
- **Dialect Recognition**: Automatically converts dialect words to Standard German using a customizable dictionary.
- **Fast Processing**: Efficient transcription using optimized models.
- **Logging**: Comprehensive logging for monitoring and debugging.

## Architecture

The project is structured as follows:

```
telegram-dialect-bot/
├── docker-compose.yml         # Defines the services for the containers
├── .env.example               # Template for environment variables
├── .dockerignore              # Files to ignore when building Docker images
├── README.md                  # Project documentation
├── telegram-bot/              # Telegram bot service
│   ├── Dockerfile             # Dockerfile for the Telegram bot
│   ├── pyproject.toml         # Python project configuration
│   ├── uv.lock                # Locked dependencies
│   ├── .env.example           # Environment variables for the bot
│   └── src/                   # Source code for the bot
│       ├── __init__.py
│       ├── main.py
│       ├── config.py
│       ├── models.py
│       ├── bot_handlers.py
│       └── api_client.py
├── transcription-service/      # Transcription service
│   ├── Dockerfile             # Dockerfile for the transcription service
│   ├── pyproject.toml         # Python project configuration
│   ├── uv.lock                # Locked dependencies
│   ├── .env.example           # Environment variables for the service
│   └── src/                   # Source code for the service
│       ├── __init__.py
│       ├── main.py
│       ├── config.py
│       ├── models.py
│       ├── interfaces.py
│       ├── repositories.py
│       ├── audio_processor.py
│       ├── transcription_service.py
│       └── api/               # API for the transcription service
│           ├── __init__.py
│           ├── routes.py
│           └── schemas.py
├── model-server/              # HuggingFace TGI model
│   ├── Dockerfile             # Dockerfile for the TGI model
│   └── config.json            # Configuration for the TGI model
└── data/                      # Data files
    ├── dialect_dictionary.json # Dialect dictionary
    └── models/                # Directory for model files
        └── .gitkeep
```

## Setup Instructions

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd telegram-dialect-bot
   ```

2. **Copy the environment variable templates**:
   ```bash
   cp .env.example .env
   cp telegram-bot/.env.example telegram-bot/.env
   cp transcription-service/.env.example transcription-service/.env
   ```

3. **Edit the `.env` files** to add your configuration, including API keys and model settings.

4. **Build and run the containers** using Docker Compose:
   ```bash
   docker-compose up --build
   ```

## Usage

1. Start a conversation with your bot on Telegram.
2. Send `/start` to see the welcome message.
3. Send a voice message or audio file.
4. Wait for the transcription result.

## Configuration

### Environment Variables

- **TELEGRAM_BOT_TOKEN**: Your Telegram bot token.
- **MODEL_NAME**: The name of the Whisper model to use.
- **DIALECT_DICTIONARY_PATH**: Path to the dialect dictionary JSON file.

### Dialect Dictionary

Customize the dialect dictionary by editing `data/dialect_dictionary.json` to map dialect words to their Standard German equivalents.

## Acknowledgments

- OpenAI Whisper for speech recognition.
- python-telegram-bot for Telegram integration.
- HuggingFace Transformers for model hosting.