# Whisper Fine-tuning with LoRA

This directory contains a modular implementation for fine-tuning Whisper models on Swiss German using LoRA (Low-Rank Adaptation) and 8-bit quantization with Modal.

## Running the Training
To start the fine-tuning process, run with Modal directly (from within the `model_training/` directory):

```bash
modal run --detach -m fine_tune.train
```

A web endpoint where you can monitor the training progress with tensorboard will be available at `https://{modal_account_name}--{config.modal.app_name}-monitor-dev.modal.run/`.

## Project Structure

```
model_training/fine_tune/
├── __main__.py           # Entry point for the module when run with `python -m fine_tune`.
├── train.py      # Main training orchestration script
├── config.py             # Configuration management
├── data_loader.py        # Data loading and preprocessing utilities
├── model_loader.py       # Model loading and LoRA configuration
├── utils.py              # Utility functions and data collator
├── trainer.py            # Custom trainer with BLEU evaluation
├── set_up_modal.ipynb    # Utilities for easy deletion/file-upload to Modal.
└── README.md             # This file
```

## Files Overview

### `config.py`
Contains all configuration classes and parameters:
- **`ModelConfig`**: Model-related settings (Whisper model, LoRA parameters)
- **`DataConfig`**: Data processing settings (datasets, filtering, preprocessing)
- **`TrainingConfig`**: Training parameters (batch sizes, learning rates, evaluation)
- **`ModalConfig`**: Modal-specific settings (GPU, timeout, paths)

### `data_loader.py`
Data loading and preprocessing:
- **`SwissGermanDataLoader`**: Handles loading and combining SwissDial and SPC datasets
- **`load_data()`**: Loads, filters, and combines datasets with proper audio sampling
- **`prepare_data()`**: Converts raw audio and text to model-ready features and labels
- Includes Swiss German text normalization and dataset interleaving

### `model_loader.py`
Model loading and LoRA configuration:
- **`WhisperModelLoader`**: Handles Whisper model loading and LoRA adaptation
- **`load_model()`**: Loads base Whisper model and applies LoRA configuration
- **`_apply_lora()`**: Configures LoRA parameters (rank, alpha, target modules, etc.)
- Manages generation config and quantization settings

### `utils.py`
Utility functions and classes:
- **`DataCollatorSpeechSeq2SeqWithPadding`**: Custom data collator for speech-to-text tasks
- **`normalize_text()`**: Text normalization function for Swiss German

### `trainer.py`
Custom training functionality:
- **`CustomWhisperTrainer`**: Extends `Seq2SeqTrainer` with BLEU metric evaluation
- Handles evaluation for quantized models
- Provides detailed evaluation logging

### `train.py`
Main training orchestration script:
- Sets up Modal environment and manages GPU resources
- Orchestrates the complete training pipeline
- Integrates DataLoader and ModelLoader classes
- Manages model saving, checkpointing, and final evaluation

## Configuration

All hyperparameters and settings are centralized in `config.py`. Key configuration sections:

### Model Configuration
```python
@dataclass
class ModelConfig:
    whisper_model: str = "openai/whisper-base"
    language: str = "German"
    task: str = "translate"
    lora_r: int = 32
    lora_alpha: int = 64
    # ... more LoRA settings
```

### Training Configuration
```python
@dataclass
class TrainingConfig:
    per_device_train_batch_size: int = 8
    learning_rate: float = 1e-3
    num_train_epochs: int = 5
    # ... more training settings
```

## Usage

To modify training parameters:

1. **Edit configuration**: Modify the relevant configuration class in `config.py`
2. **Run training**: Execute the main script
   ```bash
   modal run train.py
   ```

## Key Features

- **Modular Design**: Clean separation of concerns
- **Type Hints**: Full type annotation for better code quality
- **Configurable**: Easy parameter adjustment without code changes
- **BLEU Evaluation**: Custom evaluation with BLEU metrics
- **Error Handling**: Proper error handling and logging
- **Modal Integration**: Optimized for Modal's serverless GPU platform

## Customization

### Adding New Datasets
1. Add dataset configuration to `DataConfig` in `config.py`
2. Modify the `SwissGermanDataLoader` class in `data_loader.py`

### Changing Model Architecture
1. Update `ModelConfig` with new model parameters
2. Modify the `WhisperModelLoader` class in `model_loader.py` if needed

### Adjusting Training Parameters
1. Update `TrainingConfig` in `config.py`
2. No code changes needed in the main script

## Benefits of This Structure

1. **Maintainability**: Easy to understand and modify with clear separation of concerns
2. **Reusability**: Components can be reused across projects (DataLoader, ModelLoader)
3. **Testing**: Individual components can be tested separately
4. **Modularity**: Clean architecture with dedicated classes for data and model handling
5. **Documentation**: Self-documenting configuration and class-based organization
6. **Version Control**: Changes to parameters and logic are tracked independently
7. **Collaboration**: Team members can work on different components simultaneously
8. **Extensibility**: Easy to add new data sources or model configurations

## Next Steps

Consider adding:
- Configuration validation
- Command-line argument parsing
- Experiment tracking integration
- Multiple configuration presets
- Automated hyperparameter tuning