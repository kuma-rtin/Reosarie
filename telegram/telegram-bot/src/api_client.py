"""API client for the transcription service."""

from pathlib import Path

import requests

from .models import TranscriptionResponse


class TranscriptionServiceClient:
    """
    Client for interacting with the transcription service API.
    """

    def __init__(self, base_url: str):
        self.base_url = base_url

    def transcribe_audio(self, audio_file_path: Path) -> TranscriptionResponse:
        """
        Send audio file to transcription service and get the result.
        """
        with open(audio_file_path, "rb") as audio_file:
            response = requests.post(
                f"{self.base_url}/transcribe", files={"file": audio_file}
            )
            response.raise_for_status()
            return TranscriptionResponse.from_dict(response.json())

    def get_model_name(self) -> str:
        """
        Get the name of the currently loaded model from the transcription service.
        """
        response = requests.get(f"{self.base_url}/model")
        response.raise_for_status()
        return response.json().get("model", "unknown")
