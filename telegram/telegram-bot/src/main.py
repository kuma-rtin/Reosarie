"""Main entry point for the Telegram Dialect Transcription Bot."""

import asyncio

from .config import cfg
from .logging_config import setup_logging, logger
from .api_client import TranscriptionServiceClient
from .bot_handlers import TranscriptionBot


def main():
    """Main function to run the bot."""

    setup_logging(cfg)

    try:
        # Initialize services
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        transcription_service = TranscriptionServiceClient(cfg.model_api_url)

        # Create and run bot
        bot = TranscriptionBot(
            config=cfg,
            transcription_service=transcription_service,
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
