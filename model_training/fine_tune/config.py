"""Configuration file for Whisper fine-tuning with LoRA."""

from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass
class ModelConfig:
    """Model-related configuration."""

    whisper_model: str = "openai/whisper-base"
    language: str = "German"
    task: str = "translate"

    # LoRA configuration
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    lora_bias: str = "none"
    lora_target_modules: List[str] = None
    loftq_bits: int = 8

    def __post_init__(self):
        if self.lora_target_modules is None:
            self.lora_target_modules = ["q_proj", "v_proj"]


@dataclass
class DataConfig:
    """Data-related configuration."""

    spc_source: str = "yanickschraner/swiss_parliament_corpus"
    swissdial_source: str = "SwissDial"
    st21_source: str = "SwissText2021_test"
    archimob_url: str = "https://huggingface.co/datasets/statworx/swiss-dialects"

    # Data filtering
    target_cantons: List[str] = None

    # Data processing
    sampling_rate: int = 16_000
    # Probabilities for interleaving SwissDial and SPC datasets, e.g., [0.3, 0.7]
    # will result in 30% of samples from SwissDial and 70% from SPC
    interleave_probabilities: List[float] = None
    interleave_stopping_strategy: str = (
        "all_exhausted"  # Only stop when both datasets are exhausted
    )
    shuffle_seed: int = 42
    num_proc: int = 16

    def __post_init__(self):
        if self.target_cantons is None:
            self.target_cantons = ["ZH", "SG"]  # ["ZH", "SG", "TG", "AR", "AI", "GL"]
        if self.interleave_probabilities is None:
            self.interleave_probabilities = [0.5, 0.5]


@dataclass
class TrainingConfig:
    """Training-related configuration."""

    # Basic training parameters
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 8
    gradient_accumulation_steps: int = 1
    learning_rate: float = 2e-4
    num_train_epochs: int = 10
    warmup_steps: int = 100

    # Optimization
    fp16: bool = True
    lr_scheduler_type: str = "cosine"
    weight_decay: float = 0.01

    # Generation
    generation_max_length: int = 128
    max_eval_length: int = 448
    num_beams: int = 1
    do_sample: bool = False

    # Logging and evaluation
    logging_strategy: str = "steps"
    logging_steps: int = 250
    eval_strategy: str = "steps"
    eval_steps: int = 500

    # Saving
    save_strategy: str = "steps"
    save_steps: int = 500
    save_total_limit: int = 2

    # Model selection
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_bleu"

    # Hub integration
    push_to_hub: bool = True
    hub_strategy: str = "end"

    # Early stopping
    early_stopping_patience: int = 3

    # Other
    remove_unused_columns: bool = False  # required as the PeftModel forward doesn't have the signature of the wrapped model's forward
    report_to: List[str] = None

    def __post_init__(self):
        if self.report_to is None:
            self.report_to = ["tensorboard"]


@dataclass
class ModalConfig:
    """Modal-specific configuration."""

    app_name: str = "fine-tune-whisper"
    python_version: str = "3.12"
    gpu: str = "A10g"
    timeout: int = 24 * 60 * 60  # 24 hours
    volume_name: str = "ft-data"
    vol_mount_path: Path = Path("/vol")

    # Secret names
    hf_secret_name: str = "huggingface-secret"

    # Restart tracking
    restart_tracker_name: str = "finetune-restart-tracker"

    @property
    def data_dir(self) -> Path:
        return self.vol_mount_path / "data"

    @property
    def log_dir(self) -> Path:
        return self.vol_mount_path / "logs"

    @property
    def output_dir(self) -> Path:
        return self.vol_mount_path / "whisper_ft"

    @property
    def model_save_dir(self) -> Path:
        return self.output_dir / "model"

    @property
    def tokenizer_save_dir(self) -> Path:
        return self.output_dir / "tokenizer"


@dataclass
class Config:
    """Main configuration class combining all configs."""

    model: ModelConfig = None
    data: DataConfig = None
    training: TrainingConfig = None
    modal: ModalConfig = None

    def __post_init__(self):
        if self.model is None:
            self.model = ModelConfig()
        if self.data is None:
            self.data = DataConfig()
        if self.training is None:
            self.training = TrainingConfig()
        if self.modal is None:
            self.modal = ModalConfig()


# Default configuration instance
def get_default_config() -> Config:
    """Get the default configuration."""
    return Config()


# Package requirements
MODAL_PACKAGES = [
    "accelerate",
    "transformers",
    "huggingface_hub",
    "torch",
    "datasets<4.0.0",
    "evaluate",
    "tensorboard",
    "peft",
    "unidecode",
    "torchcodec",
    "librosa",
    "soundfile",
    "bitsandbytes",
]
