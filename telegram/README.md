# Telegram Dialect Transcription Bot

A Telegram bot that transcribes dialectal German speech to Standard German using Whisper and (in the future) a customizable dialect dictionary.

## Features

- **Voice Message Transcription**: Send voice messages and get Standard German transcriptions
- **Audio File Support**: Supports various audio formats (MP3, WAV, OGG, etc.)
- **Dialect Recognition**: Automatically converts dialect words to Standard German
- **Fast Processing (even on CPUs)**: Fast transcription using small Whisper models
- **Logging**: Comprehensive logging for monitoring and debugging

## Architecture

The bot is built with a modular architecture following SOLID principles:

```
reosarie_telegram/
├── config.py               # Configuration management
├── models.py               # Data models and types
├── interfaces.py           # Abstract interfaces
├── repositories.py         # Data access layer
├── audio_processor.py      # Audio processing utilities
├── transcription_service.py # Whisper transcription service
├── bot_handlers.py         # Telegram bot handlers
├── main.py                 # Main entry point
└── __init__.py             # Package initialization
```

## Prerequisites

- Python 3.12
- [uv](https://docs.astral.sh/uv/) (for dependency management)
- FFmpeg (for audio processing)

### Installing uv

**Unix (Linux/macOS):**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows:**
```bash
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**Alternative (with pip):**
```bash
pip install uv
```

### Installing FFmpeg

**Ubuntu/Debian:**
```bash
sudo apt update
sudo apt install ffmpeg
```

**macOS:**
```bash
brew install ffmpeg
```

**Windows:**
Download from [https://ffmpeg.org/download.html](https://ffmpeg.org/download.html)

## Installation

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd reosarie_telegram
   ```

2. **Install dependencies with uv:**
   ```bash
   uv sync
   ```

   This will automatically create a virtual environment and install all dependencies.

3. **For development dependencies:**
   ```bash
   uv sync --extra dev
   ```

4. **Set up environment variables:**
   ```bash
   cp .env.example .env
   ```

   Edit `.env` and add your configuration:
   ```
   TELEGRAM_BOT_TOKEN=your_bot_token_here
   MODEL_NAME=openai/whisper-small
   ```

## Configuration

### Telegram Bot Setup

1. Create a new bot with [@BotFather](https://t.me/botfather) on Telegram
2. Get your bot token and add it to the `.env` file
3. Optional: Set bot commands in BotFather:
   ```
   start - Start the bot and see welcome message
   help - Show help information
   status - Check bot status
   ```

### Whisper Model Configuration

The bot supports any Whisper model from HuggingFace. Popular options:

- `openai/whisper-tiny` - Fastest, least accurate
- `openai/whisper-small` - A bit larger and slower
- `openai/whisper-medium` - Better accuracy, slower
- `openai/whisper-large-v3` - Best accuracy, slowest

For dialect-specific models, you can search HuggingFace or fine-tune your own models.

### Dialect Dictionary

Customize the dialect dictionary by editing `data/dialect_dictionary.json`:

```json
{
  "dialect_word": "standard_german_equivalent",
  "grüezi": "guten tag",
  "chuchichäschtli": "küchenschrank"
}
```

## Usage

### Running the Bot

**Run as module from top directory (`telegram/`) with uv:**
_This is necessary because it will append the `telegram/` folder to the pythonpath._
```bash
uv run python -m reosarie_telegram
```

### Using the Bot

1. Start a conversation with your bot on Telegram
2. Send `/start` to see the welcome message
3. Send a voice message or audio file
4. Wait for the transcription result

## Configuration Options

Modify `reosarie_telegram/config.py` to customize:

```python
@dataclass
class BotConfig:
    # Model settings
    model_name: str = "openai/whisper-small"
    sample_rate: int = 16000
    language: str = "de"

    # File limits
    max_audio_duration: int = 300  # seconds

    # Paths
    temp_dir: Path = Path("./temp")
    logs_dir: Path = Path("./logs")
    dictionary_path: Path = Path("./data/dialect_dictionary.json")
```

## Development

### Project Structure

- **config.py**: Configuration management with environment variable support
- **models.py**: Data classes for transcription results and metadata
- **interfaces.py**: Abstract base classes for dependency injection
- **repositories.py**: Dictionary data access with caching
- **audio_processor.py**: Audio preprocessing optimized for Whisper
- **transcription_service.py**: Whisper integration with dialect correction
- **bot_handlers.py**: Telegram bot event handlers
- **main.py**: Application entry point with service initialization

### Adding New Features

1. **New Dialect Support**: Add entries to `dialect_dictionary.json`
2. **Custom Audio Processing**: Extend `WhisperAudioProcessor`
3. **Different Models**: Implement new `ITranscriptionService`
4. **Additional Commands**: Add handlers in `TranscriptionBot`

## Acknowledgments

- [OpenAI Whisper](https://github.com/openai/whisper) for speech recognition
- [python-telegram-bot](https://github.com/python-telegram-bot/python-telegram-bot) for Telegram integration
- [HuggingFace Transformers](https://github.com/huggingface/transformers) for model hosting
