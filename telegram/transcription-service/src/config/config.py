"""Configuration management for the Transcription Service."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings


class ServiceConfig(BaseSettings):
    """Service configuration settings."""

    hf_token: str = Field(..., alias="HF_TOKEN")

    # Model
    model_name: str = Field(default="openai/whisper-base", alias="MODEL_NAME")
    adapter_name: str | None = Field(
        default="kuma-rtin/whisper_swissdial-spc", alias="ADAPTER_NAME"
    )  # Optional Whisper adapter
    sample_rate: int = Field(default=16000, alias="SAMPLE_RATE")
    language: str = Field(default="de", alias="LANGUAGE")
    task: str = Field(default="transcribe", alias="TASK")

    # Transcription service type: "local" or "remote"
    transcription_service_type: str = Field(
        default="remote",
        description="Type of transcription service to use: 'local' or 'remote'. Be sure to configure the corresponding settings in the docker compose (e.g., depends_on).",
        alias="TRANSCRIPTION_SERVICE_TYPE",
    )
    whisper_server_url: str = Field(
        default="http://whisper-server:8080", alias="WHISPER_SERVER_URL"
    )

    # Paths
    temp_dir: Path = Field(default=Path("./temp"), alias="TEMP_DIR")
    logs_dir: Path = Field(default=Path("./logs"), alias="LOGS_DIR")
    dictionary_path: Path = Field(
        default=Path("./data/dialect_dictionary.json"), alias="DICTIONARY_PATH"
    )

    # Processing settings
    max_file_size: int = Field(default=10, alias="MAX_FILE_SIZE")  # Max file size in MB
    max_audio_duration: int = Field(default=300, alias="MAX_AUDIO_DURATION")
    chunk_length: int = Field(default=30, alias="CHUNK_LENGTH")

    # Concurrency
    max_workers: int = Field(default=2, alias="MAX_WORKERS")

    # Logging
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    log_rotation: str = Field(default="10 MB", alias="LOG_ROTATION")
    log_retention: str = Field(default="1 week", alias="LOG_RETENTION")
    log_compression: str = Field(default="zip", alias="LOG_COMPRESSION")

    # API settings
    host: str = Field(default="0.0.0.0", alias="HOST")
    port: int = Field(default=8000, alias="PORT")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
