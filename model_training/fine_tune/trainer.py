"""Custom trainer for Whisper fine-tuning with BLEU evaluation."""

from typing import Dict, List

import torch
import evaluate
from tqdm import tqdm
from datasets import Dataset
from transformers import Seq2SeqTrainer, WhisperProcessor


class CustomWhisperTrainer(Seq2SeqTrainer):
    """
    Custom Trainer to handle evaluation with BLEU metric for Whisper model.
    """

    def __init__(
        self,
        eval_dataset_for_bleu: Dataset = None,
        additional_eval_datasets: Dict[str, Dataset] = None,
        processor: WhisperProcessor = None,
        max_eval_length: int = 448,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.eval_dataset_for_bleu = eval_dataset_for_bleu
        self.additional_eval_datasets = additional_eval_datasets
        self.processor = processor
        self.metric = evaluate.load("bleu")
        self.metric_name = self.metric.name  # "bleu"
        self.max_eval_length = max_eval_length

    def evaluate(
        self,
        eval_dataset=None,
        ignore_keys: List[str] = None,
        metric_key_prefix: str = "eval",
    ) -> Dict[str, float]:
        # Skip the default evaluation that causes issues with quantized models
        if self.eval_dataset_for_bleu is not None:
            return self.custom_evaluate()
        else:
            return {"eval_loss": 0.0}

    def custom_evaluate(self) -> Dict[str, float]:
        """
        Custom evaluation loop to compute BLEU on the main eval dataset and any additional datasets.
        Will create metrics with dataset name prefixes for additional datasets (e.g., "{dataset_name}_eval_bleu")
        """

        print("Starting custom evaluation...")
        self.model.eval()

        # Evaluate on the main eval dataset
        results = self._custom_evaluate(self.eval_dataset_for_bleu)

        # Evaluate on any additional datasets
        if self.additional_eval_datasets:
            for name, dataset in self.additional_eval_datasets.items():
                print(f"Evaluating on additional dataset: {name}")
                additional_results = self._custom_evaluate(dataset)
                # Prefix the metric keys with the dataset name
                prefixed_results = {
                    f"{name}_{k}": v for k, v in additional_results.items()
                }
                results.update(prefixed_results)

        # Log all metrics
        self.log(results)
        print("Evaluation BLEU scores")
        for name, value in results.items():
            print(f"  - {name}: {value:.4f}")

        self.model.train()  # Switch back to training mode
        return results

    def _custom_evaluate(self, eval_dataset: Dataset) -> Dict[str, float]:
        predictions = []
        references = []

        # Create a simple dataloader
        eval_dataloader = self.get_eval_dataloader(eval_dataset)

        with torch.no_grad():
            for batch in tqdm(eval_dataloader, desc="Custom Evaluation"):
                input_features = batch["input_features"].to(self.model.device)

                # Generate predictions
                predicted_ids = self.model.generate(
                    input_features,
                    attention_mask=batch["attention_mask"].to(self.model.device),
                    max_length=self.max_eval_length,
                    num_beams=1,
                    do_sample=False,
                )

                # Decode predictions and references
                pred_str = self.processor.batch_decode(
                    predicted_ids, skip_special_tokens=True
                )

                # Handle labels (remove -100 tokens)
                labels = batch["labels"]
                labels[labels == -100] = self.processor.tokenizer.pad_token_id
                label_str = self.processor.batch_decode(
                    labels, skip_special_tokens=True
                )

                # Clean up predictions and references
                pred_str = [pred.strip() for pred in pred_str]
                label_str = [ref.strip() for ref in label_str]

                predictions.extend(pred_str)
                references.extend(label_str)

        bleu = self.metric.compute(predictions=predictions, references=references)
        bleu = bleu["bleu"]

        metrics = {f"eval_{self.metric_name}": bleu}

        # Print some examples for debugging
        print("\nSample predictions vs references:")
        for i in range(min(3, len(predictions))):
            print(f"Pred: {predictions[i]}")
            print(f"Ref:  {references[i]}")
            print("-" * 50)

        return metrics
