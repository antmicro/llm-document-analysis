# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Class for the document analysis dataset.
"""

from pathlib import Path
from typing import Any, List, Optional, Tuple

from kenning.core.dataset import Dataset
from kenning.core.measurements import Measurements

from llm_document_analysis.utils.dataset.loader import DatasetLoader
from llm_document_analysis.utils.dataset.strategies import SourceRegex


class DocumentAnalysisDataset(Dataset):
    """
    Dataset wrapper for document analysis.

    The input is a set of prompts for the model.
    The dataset also contains exemplary answers that
    the generated responses can be compared to, as well as
    information which paragraphs are relevant to the prompt.

    The paragraphs are stored in /tests/evaluate_model/docs
    and can be loaded directly in the script.
    """

    def __init__(
        self,
        root: Path = None,
        batch_size: int = 1,
        download_dataset: bool = False,
        force_download_dataset: bool = False,
        external_calibration_dataset: Optional[Path] = None,
        split_fraction_test: float = 0.2,
        split_fraction_val: Optional[float] = None,
        split_seed: int = 1234,
        gather_predictions: bool = False,
    ):
        """
        Prepares all structures and data required for providing data samples.

        Parameters
        ----------
        root : Path
            The path to the dataset data.
        batch_size : int
            The batch size.
        download_dataset : bool
            Downloads the dataset before taking any action. If the dataset
            files are already downloaded then they are not downloaded again.
        force_download_dataset : bool
            Forces dataset download.
        external_calibration_dataset : Optional[Path]
            Path to the external calibration dataset that can be used for
            quantizing the model. If it is not provided, the calibration
            dataset is generated from the actual dataset.
        split_fraction_test : float
            Default fraction of data to leave for model testing.
        split_fraction_val : Optional[float]
            Default fraction of data to leave for model validation.
        split_seed : int
            Default seed used for dataset split.
        gather_predictions : bool
            Determines whether returned evaluations should
            include target and predicted sentences
        """
        self.gather_predictions = gather_predictions

        self.ds = None

        super().__init__(
            root,
            batch_size,
            download_dataset,
            force_download_dataset,
            external_calibration_dataset,
            split_fraction_test,
            split_fraction_val,
            split_seed,
        )

    def prepare_input_samples(self, samples):
        return [samples]

    def prepare_output_samples(self, samples):
        return [samples]

    def prepare(self):
        loader = DatasetLoader()
        loader.add_source(
            "./llm_document_analysis/tests/evaluate_model/data/prompts.yml"
        )
        loader.current_dataset = "prompts"

        questions = []
        answers = []
        for item in loader.parse(SourceRegex()):
            questions.append(item.question)
            answers.append(item.answer)

        self.dataX = questions
        self.dataY = answers

    def get_input_mean_std(self) -> Tuple[Any, Any]:
        # Text generation is not a numerical task.
        # Every input is a list of words, that are later tokenized,
        # therefore, mean and std are not defined.
        raise NotImplementedError

    def get_class_names(self) -> List[str]:
        # Text generation is not a classification task.
        # There are no classes to be classified.
        raise NotImplementedError

    def download_dataset_fun(self):
        pass

    def get_data(self) -> Tuple[List, List]:
        return (
            self.prepare_input_samples(self.dataX),
            self.prepare_output_samples(self.dataY),
        )

    def get_data_unloaded(self) -> Tuple[List, List]:
        raise NotImplementedError

    def train_test_split_representations(self) -> Tuple[List, ...]:
        raise NotImplementedError

    def evaluate(self, predictions: List, targets: List) -> Measurements:
        from rouge_score import rouge_scorer

        metrics = ["rouge1", "rouge2", "rouge3", "rougeL"]
        scorer = rouge_scorer.RougeScorer(metrics, use_stemmer=True)

        measurements = Measurements()

        for prediction, target in zip(predictions, targets):
            scores = scorer.score(target, prediction)

            for metric in metrics:
                measurements.accumulate(
                    metric, scores[metric].fmeasure, lambda: 0
                )

            if self.gather_predictions:
                measurements.add_measurement(
                    "predictions",
                    [
                        {
                            "target": target,
                            "prediction": prediction,
                        }
                    ],
                )
        measurements.accumulate("total", len(targets), lambda: 0)
        return measurements
