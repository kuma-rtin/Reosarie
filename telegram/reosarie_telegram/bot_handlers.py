"""Telegram bot handlers and main bot logic."""

from typing import Literal, Callable, Coroutine, Any
from pathlib import Path
import time

from telegram import Update, Message
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters,
)

from .logging_config import logger
from .config import BotConfig
from .interfaces import ITranscriptionService, IAudioProcessor
from .models import AudioMetadata, TranscriptionResult


class TranscriptionBot:
    """Main Telegram bot handler class."""

    def __init__(
        self,
        config: BotConfig,
        transcription_service: ITranscriptionService,
        audio_processor: IAudioProcessor,
    ):
        """
        Initialize the Telegram bot.

        Args:
            config: Bot configuration
            transcription_service: Service for transcription
            audio_processor: Service for audio processing
        """
        self.config = config
        self.transcription_service = transcription_service
        self.audio_processor = audio_processor

        # Ensure directories exist
        config.temp_dir.mkdir(parents=True, exist_ok=True)
        config.logs_dir.mkdir(parents=True, exist_ok=True)

    async def start_command(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        """Handle /start command."""
        welcome_message = (
            "🎙️ *Hoi, fang a reasô!*\n\n"
            "Sende mir eine Sprachnachricht und ich transkribiere "
            "sie auf Hochdeutsch.\n\n"
            "Unterstützte Formate: Sprachnachrichten, Audio-Dateien\n"
            "Maximale Dauer: 5 Minuten\n\n"
            "Befehle:\n"
            "/start - Diese Nachricht anzeigen\n"
            "/help - Hilfe anzeigen\n"
            "/status - Bot-Status prüfen"
        )
        await update.message.reply_text(welcome_message, parse_mode="Markdown")  # type: ignore - message is not None here

    async def help_command(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        """Handle /help command."""
        help_text = (
            "📖 *Hilfe*\n\n"
            "Aso gôht as:\n"
            "1. Nimm eine Sprachnachricht im Dialekt auf\n"
            "2. Sende sie an den Bot\n"
            "3. Warte auf die Transkription"
        )
        await update.message.reply_text(help_text, parse_mode="Markdown")  # type: ignore - message is not None here

    async def about_command(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        """Handle /about command."""
        status = (
            "✅ *Übr mi:*\n\n"
            f"Model: `{self.config.model_name}`\n"
            f"Sprache: Deutsch\n"
            f"Max. Dauer: {self.config.max_audio_duration}s\n"
            "System: Online"
        )
        await update.message.reply_text(status, parse_mode="Markdown")  # type: ignore - message is not None here

    async def handle_voice(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        logger.info("Handling voice input...")
        await self._handle_media(
            update,
            context,
            kind="voice",
            downloader=self._download_voice,
        )

    async def handle_audio(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        logger.info("Handling audio file...")
        await self._handle_media(
            update,
            context,
            kind="audio",
            downloader=self._download_audio,
        )

    async def _handle_media(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
        *,
        kind: Literal["voice", "audio"],
        downloader: Callable[
            [Message, ContextTypes.DEFAULT_TYPE], Coroutine[Any, Any, Path]
        ],
    ) -> None:
        """Shared handler for voice and audio messages."""
        message = update.message
        processing_msg = await message.reply_text("🔄 I beô dra...")  # type: ignore - message is not None here

        try:
            file_path = await downloader(message, context)  # type: ignore - message is not None here

            if not await self.audio_processor.validate_audio(file_path):
                await processing_msg.edit_text(
                    "⚠️ Audio-Datei ischt z'groß odr z'lang. "
                    f"Max: {self.config.max_audio_duration}s"
                )
                return

            media = getattr(message, kind)

            metadata = AudioMetadata(
                file_id=media.file_id,
                user_id=message.from_user.id,  # type: ignore - message is not None here
                duration=media.duration,
                file_size=media.file_size,
                mime_type=media.mime_type,
            )

            result = await self._process_transcription(file_path, metadata)

            await self._send_transcription_result(message, result)  # type: ignore - message is not None here

            # Clean up
            file_path.unlink(missing_ok=True)
            await processing_msg.delete()

        except Exception as e:
            logger.error(f"Error processing {kind}: {e}")
            await processing_msg.edit_text("❌ Jössos, an Fehlar! Bitte probiers nôml.")

    async def _download_voice(
        self, message: Message, context: ContextTypes.DEFAULT_TYPE
    ) -> Path:
        """Download voice message to temporary file."""
        file = await context.bot.get_file(message.voice.file_id)  # type: ignore - voice is not None here
        file_path = self.config.temp_dir / f"voice_{message.message_id}.ogg"
        await file.download_to_drive(file_path)
        return file_path

    async def _download_audio(
        self, message: Message, context: ContextTypes.DEFAULT_TYPE
    ) -> Path:
        """Download audio file to temporary file."""
        file = await context.bot.get_file(message.audio.file_id)  # type: ignore - message is not None here
        file_extension = (
            message.audio.file_name.split(".")[-1] if message.audio.file_name else "mp3"  # type: ignore - message is not None here
        )
        file_path = (
            self.config.temp_dir / f"audio_{message.message_id}.{file_extension}"
        )
        await file.download_to_drive(file_path)
        return file_path

    async def _process_transcription(
        self, file_path: Path, metadata: AudioMetadata
    ) -> TranscriptionResult:
        """Process audio file and generate transcription."""
        start_time = time.time()

        audio_data = await self.audio_processor.process_audio_file(file_path)

        transcribed_text = await self.transcription_service.transcribe(
            audio_data, self.config.sample_rate
        )

        processing_time = time.time() - start_time

        result = TranscriptionResult(
            text=transcribed_text,
            original_text=transcribed_text,
            corrections={},  # TODO
            processing_time=processing_time,
        )

        logger.info(
            f"Processed audio from user {metadata.user_id} in {processing_time:.2f}s"
        )

        return result

    async def _send_transcription_result(
        self, message: Message, result: TranscriptionResult
    ) -> None:
        """Send transcription result to user."""
        response = (
            "📝 *Uf Hohdütsch:*\n\n"
            f"{result.text}\n\n"
            f"⏱️ _Verarbeitet in {result.processing_time:.1f}s_"
        )

        await message.reply_text(response, parse_mode="Markdown")

    async def _post_init(self, application: Application) -> None:
        """Called after the bot is initialized and ready."""
        logger.info("Bot is running!")

    def run(self) -> None:
        """Start the bot."""
        # Create application
        application = Application.builder().token(self.config.telegram_token).build()

        # Add post_init callback for startup message
        application.post_init = self._post_init

        # Add handlers
        application.add_handler(CommandHandler("start", self.start_command))
        application.add_handler(CommandHandler("help", self.help_command))
        application.add_handler(CommandHandler("about", self.about_command))
        application.add_handler(MessageHandler(filters.VOICE, self.handle_voice))
        application.add_handler(MessageHandler(filters.AUDIO, self.handle_audio))

        # Start bot
        application.run_polling(allowed_updates=Update.ALL_TYPES)
