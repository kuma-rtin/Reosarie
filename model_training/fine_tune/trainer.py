"""Custom trainer for Whisper fine-tuning with BLEU evaluation."""

from typing import Dict, List

import torch
import evaluate
from tqdm import tqdm
from transformers import Seq2SeqTrainer


class CustomWhisperTrainer(Seq2SeqTrainer):
    """
    Custom Trainer to handle evaluation with BLEU metric for Whisper model.
    """

    def __init__(
        self,
        eval_dataset_for_bleu=None,
        processor=None,
        max_eval_length: int = 448,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.eval_dataset_for_bleu = eval_dataset_for_bleu
        self.processor = processor
        self.metric = evaluate.load("bleu")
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
        print("Starting custom evaluation...")
        self.model.eval()
        predictions = []
        references = []

        # Create a simple dataloader
        eval_dataloader = self.get_eval_dataloader(self.eval_dataset_for_bleu)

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

        # Log the results
        metrics = {"eval_bleu": bleu}
        self.log(metrics)
        print(f"Evaluation BLEU: {bleu:.4f}")

        # Print some examples for debugging
        print("\nSample predictions vs references:")
        for i in range(min(3, len(predictions))):
            print(f"Pred: {predictions[i]}")
            print(f"Ref:  {references[i]}")
            print("-" * 50)

        self.model.train()  # Switch back to training mode
        return metrics
