# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module containing the image parser."""

import io
from pathlib import Path
from typing import Iterator, Optional

from llm_document_analysis.config import Config
from llm_document_analysis.extract.formats import Extension, ParserResult
from llm_document_analysis.extract.images.classifiers import ImageClassifier
from llm_document_analysis.extract.images.extractors import ImageExtractor
from llm_document_analysis.extract.images.formatters import ImageFormatter
from llm_document_analysis.extract.images.pipeline import ImagePipeline
from llm_document_analysis.extract.images.routers import ImageRouter
from llm_document_analysis.extract.images.types import ImageInput
from llm_document_analysis.extract.parsers.base import Parser


class ImageParser(
    Parser,
    source_type="image",
    extensions=[
        Extension(text="png"),
        Extension(text="jpg"),
        Extension(text="jpeg"),
    ],
):
    """Parser converting images into text."""

    def __init__(
        self,
        classifier: str = "StaticClassifier",
        router: str = "PassthroughRouter",
        extractor: str = "PromptExtractor",
        formatter: str = "PlainFormatter",
        config: Optional[Config] = None,
    ) -> None:
        """
        Builds the image pipeline from the chosen stages.

        Parameters
        ----------
        classifier : str
            Name of the image classifier
        router : str
            Name of the image router
        extractor : str
            Name of the image extractor
        formatter : str
            Name of the image formatter
        config : Optional[Config]
            Configuration with parameters of the stages
        """
        self.pipeline = ImagePipeline(
            classifier=ImageClassifier.from_name(classifier, config),
            router=ImageRouter.from_name(router, config),
            extractor=ImageExtractor.from_name(extractor, config),
            formatter=ImageFormatter.from_name(formatter, config),
        )

    def _prepare_content(self, raw: io.BufferedReader) -> ImageInput:
        image_format = Path(raw.name).suffix.removeprefix(".").lower()
        return ImageInput(data=raw.read(), format=image_format)

    def _scrap(self, content: ImageInput) -> Iterator[ParserResult]:
        yield from self.pipeline.run(content)
