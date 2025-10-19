"""Main entry point for the transcription service."""

import uvicorn

from src.config import ServiceConfig


def main():
    """Run the service."""
    config = ServiceConfig()  # type: ignore
    uvicorn.run(
        "src.api:app",
        host=config.host,
        port=config.port,
        log_level=config.log_level.lower(),
    )


if __name__ == "__main__":
    main()
