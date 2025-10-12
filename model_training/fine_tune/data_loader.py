"""
Data loading and preprocessing utilities for Whisper fine-tuning.
"""

from typing import Dict, Any
import datasets
from datasets import load_dataset, Audio, interleave_datasets
from transformers import WhisperFeatureExtractor, WhisperTokenizer

from .config import Config
from .utils import normalize_text


class SwissGermanDataLoader:
    """
    Handles loading and preprocessing of Swiss German datasets for Whisper fine-tuning.
    """

    def __init__(self, config: Config):
        self.config = config
        datasets.config.DOWNLOADED_DATASETS_PATH = config.modal.data_dir

    def load_data(self) -> datasets.DatasetDict:
        """
        Load and preprocess the SwissDial and SPC datasets.
        """
        spc_save_source = self.config.modal.data_dir / "SPC"
        spc = load_dataset(self.config.data.spc_source, cache_dir=spc_save_source)
        spc = spc.remove_columns(
            [
                "client_id",
                "up_votes",
                "down_votes",
                "age",
                "gender",
                "accent",
                "iou_estimate",
            ]
        )

        swissdial_source = (
            self.config.modal.data_dir / self.config.data.swissdial_source
        )
        st21_source = self.config.modal.data_dir / self.config.data.st21_source
        swiss_dial = load_dataset(str(swissdial_source), trust_remote_code=True)
        swisstext21_test = load_dataset(str(st21_source), trust_remote_code=True)

        # Filter by target cantons
        swisstext21_test["train"] = swisstext21_test["train"].filter(
            lambda x: x["canton"] in self.config.data.target_cantons
        )

        swiss_dial["swisstext_test"] = swisstext21_test["train"]
        swiss_dial = swiss_dial.rename_column("transcription", "sentence")
        swiss_dial = swiss_dial.rename_column("path", "audio")

        # Select len(swisstext21_test) samples from spc test set for balanced evaluation
        if len(spc["test"]) > len(swisstext21_test["train"]):
            swiss_dial["spc_test"] = (
                spc["test"]
                .shuffle(seed=self.config.data.shuffle_seed)
                .select(range(len(swisstext21_test["train"])))
            )

        print("First element in 'train':", swiss_dial["train"][0])
        print("First element in 'spc_test':", swiss_dial["spc_test"][0])
        print("First element in 'swisstext_test':", swiss_dial["swisstext_test"][0])

        swiss_dial = swiss_dial.cast_column(
            "audio", Audio(sampling_rate=self.config.data.sampling_rate)
        )
        spc = spc.cast_column(
            "audio", Audio(sampling_rate=self.config.data.sampling_rate)
        )

        swiss_dial["train"] = interleave_datasets(
            [swiss_dial["train"], spc["train"]],
            probabilities=self.config.data.interleave_probabilities,
            seed=self.config.data.shuffle_seed,
            stopping_strategy=self.config.data.interleave_stopping_strategy,
        )

        swiss_dial = swiss_dial.map(
            lambda x: {"sentence": normalize_text(x["sentence"])}
        )

        swiss_dial["train"] = swiss_dial["train"].shuffle(
            seed=self.config.data.shuffle_seed
        )
        swiss_dial["spc_test"] = swiss_dial["spc_test"].shuffle(
            seed=self.config.data.shuffle_seed
        )
        swiss_dial["swisstext_test"] = swiss_dial["swisstext_test"].shuffle(
            seed=self.config.data.shuffle_seed
        )

        print("Total training samples:", len(swiss_dial["train"]))
        print("Total test samples (SPC):", len(swiss_dial["spc_test"]))
        print("Total test samples (SwissText21):", len(swiss_dial["swisstext_test"]))

        return swiss_dial

    def prepare_data(
        self,
        dataset: datasets.DatasetDict,
        feature_extractor: WhisperFeatureExtractor,
        tokenizer: WhisperTokenizer,
    ) -> datasets.DatasetDict:
        """
        Prepare the dataset by computing input features and encoding target text.
        """

        def prepare_dataset(batch: Dict[str, Any]) -> Dict[str, Any]:
            # resample
            audio = batch["audio"]

            # compute log-Mel input features from input audio array
            batch["input_features"] = feature_extractor(
                audio["array"], sampling_rate=audio["sampling_rate"]
            ).input_features[0]

            # encode target text to label ids
            batch["labels"] = tokenizer(batch["sentence"]).input_ids
            return batch

        for split in dataset.keys():
            dataset[split] = dataset[split].map(
                prepare_dataset,
                remove_columns=dataset.column_names[split],
                num_proc=self.config.data.num_proc,
            )

        return dataset
