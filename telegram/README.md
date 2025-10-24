# 🎤🤖 Telegram Dialect Transcription Bot 

This project is a containerized setup for a Telegram bot that transcribes Alemannic German speech to Standard German using Whisper. A customizable dialect dictionary will be integrated into the system to enhance transcription accuracy at a later point. The architecture consists of three main components, each running in its own container:

1. **Telegram Bot**: Handles interactions with users on Telegram, receiving voice messages and sending transcription requests.
2. **Transcription Service**: Processes audio files, handles pre/post-processing, and coordinates with the model server to generate transcriptions.
3. **Whisper Server**: A dedicated whisper.cpp server that performs the actual transcription of audio data.

## 🎉 Features

- **Telegram Integration**: Seamless interaction with users via Telegram.
- **Voice Message Transcription**: Users can send dialectal voice messages to the bot and receive transcriptions in Standard German.
- **Containerized Deployment**: Easy setup and deployment using Docker and Docker Compose.
- **Peft Integration**: Supports Whisper adapters that were trained using the PEFT library.

## 🎨 Architecture

The project is structured as follows:

```
telegram-dialect-bot/
├── docker-compose.yml         # Defines the services for the containers
├── docker-compose.dev.yml     # Development overrides for Docker Compose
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
│       ├── api/               # API for the transcription service
│       │   ├── __init__.py
│       │   ├── routes.py
│       │   └── schemas.py
│       ├── config/            # Configuration management
│       │   ├── __init__.py
│       │   ├── config.py
│       │   └── logging.py
│       ├── core/              # Core interfaces and models
│       │   ├── interfaces.py
│       │   └── models.py
│       ├── services/          # Business logic services
│       │   ├── __init__.py
│       │   ├── dictionary.py
│       │   ├── file.py
│       │   ├── transcription.py
│       │   └── whisper_server_transcription.py
│       └── utils/             # Utility modules
│           ├── audio_processor.py
│           └── memory_usage.py
├── model-server/              # Whisper.cpp server
│   ├── Dockerfile             # Dockerfile for the whisper server
│   ├── docker-compose.yml     # Docker compose for standalone server
│   └── models/                # Directory for model files (.ggml format)
└── data/                      # Data files
    ├── dialect_dictionary.json # Dialect dictionary
    └── models/                # Directory for model files
        └── .gitkeep
```


## 🚀 Setup Instructions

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

3. **Edit the `.env` files** to add your configuration, including Telegram Token from the [Telegram Bot Father](https://telegram.me/BotFather), API keys and model settings.

4. **Build and run the containers** using Docker Compose:
   ```bash
   docker-compose up --build
   ```

   or for development with auto-reload:
   ```bash
   docker-compose -f docker-compose.yml -f docker-compose.dev.yml up --build
   ```

## ✨💬 Usage

1. Start a conversation with your bot on Telegram.
2. Send `/start` to see the welcome message.
3. Send a voice message or audio file.
4. Wait for the transcription result.

## ⚙️ Configuration

### Environment Variables

- **TELEGRAM_BOT_TOKEN**: Your Telegram bot token from the [Telegram Bot Father](https://telegram.me/BotFather).
- **TRANSCRIPTION_SERVICE_TYPE**: Type of transcription service to use (`remote` or `local`).
- **WHISPER_SERVER_URL**: URL of the whisper-server (only used if service type is `remote`).
- **MODEL_NAME**: The name of the Whisper model to use (only used if service type is `local`).
- **ADAPTER_NAME**: The name of the PEFT adapter model to use (optional, only for `local` mode).
- **DIALECT_DICTIONARY_PATH**: Path to the dialect dictionary JSON file.

### Dialect Dictionary

This is to be implemented properly. You will be able to enhance the accuracy of the transcriptions by adding words from your dialect to the dialect dictionary. Customize the dialect dictionary by editing `data/dialect_dictionary.json` to map dialect words to their Standard German equivalents.

*This will require a different model or another way of fine-tuning Whisper to produce dialectal outputs.*

## 🙏 Acknowledgments

- OpenAI Whisper for speech recognition.
- whisper.cpp for efficient CPU/GPU inference.
- python-telegram-bot for Telegram integration.
- HuggingFace Transformers for model support.
- PEFT library for adapter support.
- Docker and Docker Compose for containerization.
- FastAPI for building the transcription API.
- Modal for model fine-tuning.