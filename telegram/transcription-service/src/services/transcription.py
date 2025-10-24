"""Transcription service using Whisper model."""

import asyncio
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration

from src.config import logger, ServiceConfig
from src.core.interfaces import ITranscriptionService, IDictionaryRepository
from src.utils.memory_usage import log_memory_usage


class LocalWhisperTranscriptionService(ITranscriptionService):
    """Whisper-based transcription service with dialect correction."""

    def __init__(self, config: ServiceConfig, dictionary_repo: IDictionaryRepository):
        """
        Initialize the transcription service.

        Args:
            config: Service configuration
            dictionary_repo: Dictionary repository for dialect lookups
        """
        self.config = config
        self.dictionary_repo = dictionary_repo
        # Create thread pool for CPU-bound operations (audio processing, model inference)
        self._executor = ThreadPoolExecutor(max_workers=config.max_workers)
        self._load_model()

    def _load_model(self) -> None:
        """Load Whisper model and processor from HuggingFace."""
        logger.info(f"Loading model from `{self.config.model_name}`")
        try:
            self.processor = WhisperProcessor.from_pretrained(self.config.model_name)
            self.model = WhisperForConditionalGeneration.from_pretrained(
                self.config.model_name, device_map="auto"
            )
            self.device = self.model.device
            self.model.eval()
            logger.info(f"Succesfully model: {self.config.model_name}. ")
            log_memory_usage()
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise

    async def transcribe(self, audio_data: np.ndarray, sample_rate: int) -> str:
        """
        Transcribe audio data to text with dialect correction.
        Now async to allow concurrent processing of multiple requests.

        Args:
            audio_data: Audio samples as numpy array
            sample_rate: Sample rate of the audio

        Returns:
            Corrected transcription text
        """
        # Get event loop for running CPU-bound work in thread pool
        loop = asyncio.get_event_loop()

        # Step 1: Process audio (CPU-bound) - run in thread pool
        inp = await loop.run_in_executor(
            self._executor, self._process_audio, audio_data, sample_rate
        )

        # Step 2: Run model inference (GPU/CPU-bound) - run in thread pool
        transcription = await loop.run_in_executor(
            self._executor, self._run_inference, inp
        )

        # Step 3: Post-processing
        corrected_text = self._apply_corrections(transcription)

        return corrected_text

    def _process_audio(self, audio_data: np.ndarray, sample_rate: int):
        """
        Process audio for Whisper model.
        Synchronous method - runs in thread pool.

        Args:
            audio_data: Audio samples as numpy array
            sample_rate: Sample rate of the audio

        Returns:
            Processed audio tensor
        """
        inp = self.processor(
            audio_data,
            sampling_rate=sample_rate,
            return_attention_mask=True,
            return_tensors="pt",
        ).to(self.device)
        return inp

    def _run_inference(self, inp):
        """
        Run model inference.
        Synchronous method - runs in thread pool.

        Args:
            inp: Processed audio tensor

        Returns:
            Transcription text
        """
        # Generate transcription
        with torch.no_grad():
            predicted_ids = self.model.generate(**inp, task="transcribe", language="de")

        # Decode transcription
        transcription = self.processor.batch_decode(
            predicted_ids, skip_special_tokens=True
        )[0]

        return transcription

    def _apply_corrections(self, text: str) -> str:
        """
        Apply dictionary-based corrections to transcribed text.

        Args:
            text: Original transcription

        Returns:
            Corrected text
        """
        # Tokenize text
        words = self._tokenize(text)

        # Look up potential corrections
        # TODO this will not work properly yet, as Whisper will likely
        # not transcribe dialectal expressions such as 'luogo' or
        # 'güxlo' but instead output gibberish.
        try:
            corrections = self.dictionary_repo.bulk_lookup(words)
        except Exception as e:
            logger.warning(f"Dictionary lookup failed: {e}, returning original text")
            corrections = {}

        # Apply corrections
        corrected_text = text
        for dialect_word, standard_word in corrections.items():
            pattern = r"\b" + re.escape(dialect_word) + r"\b"
            corrected_text = re.sub(
                pattern, standard_word, corrected_text, flags=re.IGNORECASE
            )

        # Apply additional post-processing rules
        corrected_text = self._apply_post_processing_rules(corrected_text)

        return corrected_text

    def _tokenize(self, text: str) -> list[str]:
        """Tokenize text into words."""
        # Remove punctuation for lookup
        words = re.findall(r"\b\w+\b", text.lower())
        return words

    def _apply_post_processing_rules(self, text: str) -> str:
        """
        Apply rule-based post-processing to improve text quality.

        Args:
            text: Input text

        Returns:
            Processed text
        """
        # Capitalize first letter of sentences
        text = ". ".join(s.capitalize() for s in text.split(". "))

        # Fix common German-specific issues
        text = self._fix_german_spelling(text)

        # Remove duplicate spaces
        text = re.sub(r"\s+", " ", text)

        return text.strip()

    def _fix_german_spelling(self, text: str) -> str:
        """Apply German-specific spelling corrections."""
        # TODO add spelling corrections
        return text

    def shutdown(self) -> None:
        """
        Shutdown the service.

        Waits for active transcriptions to complete (up to 30 seconds)
        before forcing shutdown.
        """
        logger.info("Shutting down transcription service...")
        if hasattr(self, "_executor"):
            self._executor.shutdown(wait=True, cancel_futures=False)
            logger.info("Thread pool shutdown complete")

    def __del__(self):
        """Cleanup on deletion (backup safety mechanism)."""
        if hasattr(self, "_executor"):
            try:
                self._executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass  # Already shut down or in shutdown process


class PeftWhisperTranscriptionService(LocalWhisperTranscriptionService):
    """Whisper-based transcription service with PEFT model and dialect correction."""

    def _load_model(self) -> None:
        """Load a Whisper PEFT model and processor from HuggingFace."""
        from peft import PeftModel

        logger.info(
            f"Loading model from `{self.config.model_name}` with adapter `{self.config.adapter_name}`"
        )

        if not self.config.adapter_name:
            raise ValueError("Adapter name must be specified for PEFT model.")

        try:
            base_model = WhisperForConditionalGeneration.from_pretrained(
                self.config.model_name, device_map="auto"
            )
            self.model = PeftModel.from_pretrained(
                base_model,
                self.config.adapter_name,
                device_map="auto",
                is_trainable=False,
            )
            self.processor = WhisperProcessor.from_pretrained(self.config.model_name)
            self.device = self.model.device
            self.model.eval()
            logger.info(f"Succesfully model: {self.config.model_name}. ")
            log_memory_usage()
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
