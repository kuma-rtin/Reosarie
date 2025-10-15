"""
Fine-tune Whisper on Swiss German using LoRA and 8-bit quantization with Modal.

Run this script with `modal run --detach -m model_training.train` to start the fine-tuning process.
"""

import modal

from .config import get_default_config, MODAL_PACKAGES

# Load configuration
config = get_default_config()

# Setup Modal image and app
image = (
    modal.Image.debian_slim(python_version=config.modal.python_version)
    .apt_install("ffmpeg")
    .pip_install(*MODAL_PACKAGES)
)
app = modal.App(name=config.modal.app_name, image=image)
volume = modal.Volume.from_name(config.modal.volume_name)

restart_tracker_dict = modal.Dict.from_name(
    config.modal.restart_tracker_name, create_if_missing=True
)


# Track restarts
def track_restarts(restart_tracker: modal.Dict) -> int:
    if not restart_tracker.contains("count"):
        preemption_count = 0
        print(f"Starting first time. {preemption_count=}")
        restart_tracker["count"] = preemption_count
    else:
        preemption_count = restart_tracker.get("count") + 1
        print(f"Restarting after pre-emption. {preemption_count=}")
        restart_tracker["count"] = preemption_count
    return preemption_count


@app.function(volumes={config.modal.vol_mount_path: volume})
@modal.wsgi_app()
def monitor() -> object:
    import tensorboard

    board = tensorboard.program.TensorBoard()
    board.configure(logdir=str(config.modal.log_dir))
    (data_provider, deprecated_multiplexer) = board._make_data_provider()
    wsgi_app = tensorboard.backend.application.TensorBoardWSGIApp(
        board.flags,
        board.plugin_loaders,
        data_provider,
        board.assets_zip_provider,
        deprecated_multiplexer,
    )
    return wsgi_app


@app.function(
    gpu=config.modal.gpu,
    timeout=config.modal.timeout,
    volumes={config.modal.vol_mount_path: volume},
    secrets=[modal.Secret.from_name(config.modal.hf_secret_name)],
)
def finetune() -> None:
    """
    Use modal to fine-tune Whisper on Swiss German using LoRA and 8-bit quantization.

    Steps:
    1. Load and preprocess the SwissDial and SPC datasets.
    2. Set up the Whisper model with LoRA and 8-bit quantization.
    3. Train the model using a custom Trainer to handle evaluation with BLEU metric.
    4. Save the fine-tuned model and tokenizer to the mounted volume.
    """
    from transformers import (
        WhisperFeatureExtractor,
        WhisperTokenizer,
        WhisperProcessor,
        Seq2SeqTrainingArguments,
    )

    from .utils import (
        DataCollatorSpeechSeq2SeqWithPadding,
        EpochAwareEarlyStoppingCallback,
        BestModelCheckpointCallback,
    )
    from .trainer import CustomWhisperTrainer
    from .data_loader import SwissGermanDataLoader
    from .model_loader import WhisperModelLoader

    restarts = track_restarts(restart_tracker_dict)

    # Initialize data loader
    data_loader = SwissGermanDataLoader(config)
    dataset = data_loader.load_data()
    print("First Element in loaded train data:", dataset["train"][0])

    feature_extractor = WhisperFeatureExtractor.from_pretrained(
        config.model.whisper_model
    )
    tokenizer = WhisperTokenizer.from_pretrained(
        config.model.whisper_model,
        language=config.model.language,
        task=config.model.task,
    )
    processor = WhisperProcessor.from_pretrained(
        config.model.whisper_model,
        language=config.model.language,
        task=config.model.task,
    )

    dataset = data_loader.prepare_data(dataset, feature_extractor, tokenizer)

    # Initialize model loader and load model
    model_loader = WhisperModelLoader(config)
    model = model_loader.load_model()

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    # Filter config.training to only include valid Seq2SeqTrainingArguments parameters
    training_kwargs = {
        k: v
        for k, v in config.training.__dict__.items()
        if k in Seq2SeqTrainingArguments.__init__.__code__.co_varnames
    }

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(config.modal.output_dir),
        logging_dir=str(config.modal.log_dir),
        **training_kwargs,
        label_names=["labels"],
    )

    trainer = CustomWhisperTrainer(
        args=training_args,
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=dataset["spc_test"],
        eval_dataset_for_bleu=dataset["spc_test"],
        additional_eval_datasets={"swisstext21": dataset["swisstext_test"]},
        data_collator=data_collator,
        tokenizer=processor.feature_extractor,
        processor=processor,
        max_eval_length=config.training.max_eval_length,
        callbacks=[
            EpochAwareEarlyStoppingCallback(config.training.early_stopping_patience),
            BestModelCheckpointCallback(
                eval_dataset_name="swisstext21",
                metric_name="eval_bleu",
                checkpoint_dir="best_swisstext21_checkpoints",
                mode="max",
            ),
        ],
    )
    model.config.use_cache = False

    # Modal may preempt the instance after some time, so we catch the interrupt
    # and save the model. The training can be resumed from the last checkpoint.
    try:
        resume = restarts > 0
        if resume:
            print("resuming from checkpoint")
        trainer.train(resume_from_checkpoint=resume)
    except KeyboardInterrupt:  # handle possible preemption
        print("received interrupt; saving state and model")
        trainer.save_state()
        trainer.save_model()
        raise

    # Run final evaluation
    print("Running final evaluation...")
    final_metrics = trainer.evaluate()
    print(f"Final evaluation metrics: {final_metrics}")

    # Save the LoRA adapter (more efficient than full model)
    print("Saving LoRA adapter...")
    model.save_pretrained(str(config.modal.model_save_dir))

    # Save tokenizer and processor for inference
    print("Saving tokenizer and processor...")
    tokenizer.save_pretrained(str(config.modal.tokenizer_save_dir))
    processor.save_pretrained(
        str(config.modal.tokenizer_save_dir)
    )  # Save processor too

    # Save training metrics for reference
    import json

    metrics_path = config.modal.model_save_dir / "training_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(final_metrics, f, indent=2)

    volume.commit()
    print(
        f"Model, tokenizer, processor, and metrics saved to volume at {config.modal.model_save_dir}"
    )
    print(f"Final BLEU score: {final_metrics.get('eval_bleu', 'N/A')}")


def main() -> None:
    finetune()


if __name__ == "__main__":
    main()
