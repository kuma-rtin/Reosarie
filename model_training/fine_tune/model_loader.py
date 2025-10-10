"""
Model loading utilities for Whisper fine-tuning with LoRA.
"""

from transformers import WhisperForConditionalGeneration
from peft import LoraConfig, get_peft_model, LoftQConfig

from .config import Config


class WhisperModelLoader:
    """
    Handles loading and configuration of Whisper models with LoRA adaptation.
    """

    def __init__(self, config: Config):
        self.config = config

    def load_model(self) -> WhisperForConditionalGeneration:
        """
        Load the Whisper model and apply LoRA with 8-bit quantization.

        Returns:
            WhisperForConditionalGeneration model with LoRA applied
        """
        # Load base Whisper model
        model = WhisperForConditionalGeneration.from_pretrained(
            self.config.model.whisper_model, device_map="auto"
        )

        # Configure generation settings
        model.generation_config.language = self.config.model.language
        model.generation_config.task = self.config.model.task
        model.generation_config.forced_decoder_ids = None

        # Apply LoRA configuration
        model = self._apply_lora(model)

        # Disable cache for training
        model.config.use_cache = False

        print("PEFT model loaded: ", model.print_trainable_parameters())
        return model

    def _apply_lora(
        self, model: WhisperForConditionalGeneration
    ) -> WhisperForConditionalGeneration:
        """
        Apply LoRA configuration to the model.

        Args:
            model: Base Whisper model

        Returns:
            Model with LoRA applied
        """
        # See https://huggingface.co/docs/peft/main/conceptual_guides/lora
        loftq_config = LoftQConfig(loftq_bits=self.config.model.loftq_bits)

        lora_config = LoraConfig(
            r=self.config.model.lora_r,
            lora_alpha=self.config.model.lora_alpha,
            target_modules=self.config.model.lora_target_modules,
            lora_dropout=self.config.model.lora_dropout,
            bias=self.config.model.lora_bias,
            init_lora_weights="loftq",
            loftq_config=loftq_config,
        )

        return get_peft_model(model, lora_config)
