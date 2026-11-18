# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing image classifiers.
"""

from abc import ABC, abstractmethod
from typing import Optional

from openai import OpenAI

from llm_document_analysis.extract.images.base import ImagePipelineStage
from llm_document_analysis.extract.images.categories import CATEGORIES
from llm_document_analysis.extract.images.types import (
    Classification,
    ImageInput,
)
from llm_document_analysis.extract.images.vlm import ask_vlm
from llm_document_analysis.utils.logger import Logger


class ImageClassifier(ImagePipelineStage, ABC):
    """Assigns a class label to an image."""

    @classmethod
    def config_name(cls) -> str:
        if cls.__name__ == "ImageClassifier":
            return "classifier"
        return cls.__name__.lower()

    @abstractmethod
    def classify(self, image: ImageInput) -> Classification:
        ...


class StaticClassifier(ImageClassifier):
    """Assigns the same label to every image."""

    def __init__(self, label: str = "generic") -> None:
        """
        Sets the label returned for every image.

        Parameters
        ----------
        label : str
            Label assigned to every image
        """
        self.label = label

    def classify(self, image: ImageInput) -> Classification:
        return Classification(label=self.label, score=1.0)


class PromptClassifier(ImageClassifier):
    """
    Asks a VLM which of the known categories the image belongs to.
    """

    def __init__(
        self,
        model_url: str,
        model_name: str,
        temperature: float = 0.0,
        max_tokens: int = 2000,
        api_key: Optional[str] = None,
    ) -> None:
        """
        Sets up the client of the VLM server.

        Parameters
        ----------
        model_url : str
            URL of the OpenAI-compatible API
        model_name : str
            Name of the model
        temperature : float
            Sampling temperature
        max_tokens : int
            Maximum number of tokens in the response
        api_key : Optional[str]
            Key for the API
        """
        self.client = OpenAI(
            base_url=model_url, api_key=api_key or "placeholder"
        )
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        categories = "\n".join(
            f"- {name}: {category.description}"
            for name, category in CATEGORIES.items()
        )
        self.prompt = (
            "Which of the following categories does the image belong to?\n"
            f"{categories}\n"
            "- generic: anything else\n"
            "Answer with the category name only."
        )

    def classify(self, image: ImageInput) -> Classification:
        answer = ask_vlm(
            self.client,
            self.model_name,
            self.prompt,
            image,
            self.temperature,
            self.max_tokens,
        )
        answer = answer.lower().replace("_", "-").replace(" ", "-")
        found = [name for name in CATEGORIES if name in answer]
        label = "generic"
        if found:
            label = max(found, key=answer.rfind)
        Logger.info(f"Image classified as {label}")
        return Classification(label=label, score=1.0)
