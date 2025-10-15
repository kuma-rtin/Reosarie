"""Utility functions for Whisper fine-tuning."""

from dataclasses import dataclass
from typing import Any, Dict, List, Union
import os
import shutil

import torch
import unidecode
from transformers.trainer_callback import EarlyStoppingCallback
from transformers import (
    TrainerCallback,
    TrainingArguments,
    TrainerState,
    TrainerControl,
)


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """
    Data collator that will dynamically pad the inputs for speech seq2seq models.
    """

    processor: Any
    decoder_start_token_id: int

    def __call__(
        self, features: List[Dict[str, Union[List[int], torch.Tensor]]]
    ) -> Dict[str, torch.Tensor]:
        # split inputs and labels since they have to be of different lengths and need different padding methods
        # first treat the audio inputs by simply returning torch tensors
        input_features = [
            {"input_features": feature["input_features"]} for feature in features
        ]
        batch = self.processor.feature_extractor.pad(
            input_features, return_tensors="pt", return_attention_mask=True
        )

        # get the tokenized label sequences
        label_features = [{"input_ids": feature["labels"]} for feature in features]
        # pad the labels to max length
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        # replace padding with -100 to ignore loss correctly
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        # if bos token is appended in previous tokenization step,
        # cut bos token here as it's append later anyways
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels

        return batch


def normalize_text(example: str) -> str:
    """
    Normalize a sentence by removing special characters and normalizing unicode characters.
    """
    sent = example
    normalized = ""
    for c in sent:
        if c in "äöüÄÖÜ":
            normalized += c
        elif c.isalnum() or c.isspace() or c.isascii():
            dec = unidecode.unidecode(c)
            # There are some linguistic examples in the training set that include these letters from other languages
            # we don't add them to our normalized sentence
            normalized += "".join([d for d in dec if d.isprintable()])
    return normalized


class EpochAwareEarlyStoppingCallback(EarlyStoppingCallback):
    """Early stopping callback that only activates after at least one epoch is completed."""

    def __init__(
        self, early_stopping_patience: int, early_stopping_threshold: float = 0.0
    ):
        super().__init__(early_stopping_patience, early_stopping_threshold)
        self.first_epoch_completed = False

    def on_evaluate(self, args, state, control, model=None, logs=None, **kwargs):
        # Check if we've completed at least one epoch
        if state.epoch >= 1.0 and not self.first_epoch_completed:
            self.first_epoch_completed = True
            print(
                f"First epoch completed. Early stopping now active after {self.early_stopping_patience} evaluations without improvement."
            )

        # Only apply early stopping if we've completed at least one epoch
        if self.first_epoch_completed:
            super().on_evaluate(args, state, control, model, logs, **kwargs)


class BestModelCheckpointCallback(TrainerCallback):
    """
    Saves checkpoints when the model achieves a new best score on a specific evaluation set.
    """

    def __init__(
        self,
        eval_dataset_name: str,
        metric_name: str = "eval_bleu",
        checkpoint_dir: str = "best_checkpoints",
        mode: str = "max",  # 'max' for metrics like BLEU, 'min' for losses
    ):
        self.eval_dataset_name = eval_dataset_name
        self.metric_name = metric_name
        self.checkpoint_dir = checkpoint_dir
        self.mode = mode
        self.best_metric = float("-inf") if mode == "max" else float("inf")
        self.best_checkpoint_path = None

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        metrics: Dict | None = None,
        **kwargs,
    ):
        if metrics is None:
            return

        # Check if this evaluation is for our target dataset
        metric_key = f"{self.eval_dataset_name}_{self.metric_name}"
        if metric_key not in metrics:
            return

        current_metric = metrics[metric_key]
        is_best = (self.mode == "max" and current_metric > self.best_metric) or (
            self.mode == "min" and current_metric < self.best_metric
        )

        if is_best:
            self.best_metric = current_metric

            # Create checkpoint directory
            checkpoint_name = f"best_{self.eval_dataset_name}_epoch_{state.epoch:.2f}_step_{state.global_step}"
            checkpoint_path = os.path.join(
                args.output_dir, self.checkpoint_dir, checkpoint_name
            )

            print(
                f"New best {self.metric_name} on {self.eval_dataset_name}: {current_metric:.4f}"
            )
            print(f"Saving checkpoint to {checkpoint_path}")

            # Save checkpoint
            os.makedirs(checkpoint_path, exist_ok=True)
            kwargs["model"].save_pretrained(checkpoint_path)
            kwargs["tokenizer"].save_pretrained(checkpoint_path)

            # Remove previous best checkpoint to save space
            if self.best_checkpoint_path and os.path.exists(self.best_checkpoint_path):
                print(f"Removing previous best checkpoint: {self.best_checkpoint_path}")
                shutil.rmtree(self.best_checkpoint_path)

            self.best_checkpoint_path = checkpoint_path

            # Save a marker file with the metric value
            with open(os.path.join(checkpoint_path, "best_metric.txt"), "w") as f:
                f.write(f"{metric_key}: {current_metric:.4f}\n")
                f.write(f"epoch: {state.epoch:.2f}\n")
                f.write(f"step: {state.global_step}\n")

        return control
