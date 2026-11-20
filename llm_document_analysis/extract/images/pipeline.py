# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing the image pipeline connecting all stages.
"""

from typing import Iterator

from llm_document_analysis.extract.formats import ParserResult
from llm_document_analysis.extract.images.classifiers import ImageClassifier
from llm_document_analysis.extract.images.extractors import ImageExtractor
from llm_document_analysis.extract.images.formatters import ImageFormatter
from llm_document_analysis.extract.images.preprocessors import (
    ImagePreprocessor,
)
from llm_document_analysis.extract.images.routers import ImageRouter
from llm_document_analysis.extract.images.types import ImageInput


class ImagePipeline:
    """Converts an image into text by running it through all stages."""

    def __init__(
        self,
        preprocessor: ImagePreprocessor,
        classifier: ImageClassifier,
        router: ImageRouter,
        extractor: ImageExtractor,
        formatter: ImageFormatter,
    ) -> None:
        """
        Sets the stages of the pipeline.

        Parameters
        ----------
        preprocessor : ImagePreprocessor
            Stage preparing the image before the other stages
        classifier : ImageClassifier
            Stage assigning a label to the image
        router : ImageRouter
            Stage choosing the extraction for the label
        extractor : ImageExtractor
            Stage converting the image into text
        formatter : ImageFormatter
            Stage turning the text into parser results
        """
        self.preprocessor = preprocessor
        self.classifier = classifier
        self.router = router
        self.extractor = extractor
        self.formatter = formatter

    def run(self, image: ImageInput) -> Iterator[ParserResult]:
        """
        Runs the image through all stages.

        Parameters
        ----------
        image : ImageInput
            Image to convert

        Yields
        ------
        ParserResult
            Text chunks extracted from the image
        """
        image = self.preprocessor.preprocess(image)
        classification = self.classifier.classify(image)
        label = self.router.route(classification)
        extraction = self.extractor.extract(image, label)
        yield from self.formatter.format(extraction)
