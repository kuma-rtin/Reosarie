"""Configuration settings for the Telegram bot."""

from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings


class BotConfig(BaseSettings):
    """Bot configuration settings."""

    # Telegram Bot settings
    bot_token: str = Field(..., alias="TELEGRAM_BOT_TOKEN")
    model_api_url: str = Field(
        default="http://transcription-service:8000/", alias="TRANSCRIPTION_SERVICE_URL"
    )

    # Logging
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    log_rotation: str = Field(default="10 MB", alias="LOG_ROTATION")
    log_retention: str = Field(default="1 week", alias="LOG_RETENTION")
    log_compression: str = Field(default="zip", alias="LOG_COMPRESSION")

    # File limits
    max_audio_duration: int = 300  # seconds

    # Processing settings
    max_file_size: int = Field(default=5, alias="MAX_FILE_SIZE")  # Max file size in MB
    max_audio_duration: int = Field(default=300, alias="MAX_AUDIO_DURATION")
    chunk_length: int = Field(default=30, alias="CHUNK_LENGTH")
    target_sample_rate: int = Field(default=16000, alias="TARGET_SAMPLE_RATE")

    # Paths
    temp_dir: Path = Field(default=Path("./temp"), alias="TEMP_DIR")
    logs_dir: Path = Field(default=Path("./logs"), alias="LOGS_DIR")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


cfg = BotConfig()  # type: ignore # Pydantic settings instance, missing attributes are set via environment variables
