"""Main entry point for the Telegram Dialect Transcription Bot."""

import asyncio

from .config import BotConfig
from .logging_config import setup_logging, logger
from .repositories import JsonDictionaryRepository
from .audio_processor import WhisperAudioProcessor
from .transcription_service import WhisperTranscriptionService
from .bot_handlers import TranscriptionBot


async def initialize_services(config: BotConfig):
    """Initialize all services with dependency injection."""
    dictionary_repo = JsonDictionaryRepository(config.dictionary_path)
    await dictionary_repo.initialize()

    audio_processor = WhisperAudioProcessor(config)

    transcription_service = WhisperTranscriptionService(
        config=config, dictionary_repo=dictionary_repo
    )

    return transcription_service, audio_processor


def main():
    """Main function to run the bot."""
    config = BotConfig()  # type: ignore # Pydantic settings instance, missing attributes are set via environment variables

    setup_logging(config)

    try:
        # Initialize services
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        transcription_service, audio_processor = loop.run_until_complete(
            initialize_services(config)
        )

        # Create and run bot
        bot = TranscriptionBot(
            config=config,
            transcription_service=transcription_service,
            audio_processor=audio_processor,
        )

        logger.info("Bot initialized successfully. Starting...")
        bot.run()

    except KeyboardInterrupt:
        logger.info("Bot stopped by user")
    except Exception as e:
        logger.error("Fatal error: %s", e)
        raise


if __name__ == "__main__":
    main()
