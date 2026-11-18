# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing image extractors.
"""

from abc import ABC, abstractmethod
from typing import Optional

from openai import OpenAI

from llm_document_analysis.extract.images.base import ImagePipelineStage
from llm_document_analysis.extract.images.categories import CATEGORIES
from llm_document_analysis.extract.images.types import Extraction, ImageInput
from llm_document_analysis.extract.images.vlm import ask_vlm


class ImageExtractor(ImagePipelineStage, ABC):
    """Extract information the image contains into text."""

    @classmethod
    def config_name(cls) -> str:
        if cls.__name__ == "ImageExtractor":
            return "extractor"
        return cls.__name__.lower()

    @abstractmethod
    def extract(self, image: ImageInput, label: str) -> Extraction:
        ...


class PromptExtractor(ImageExtractor):
    """
    Describes the image with prompt to a VLM.
    """

    def __init__(
        self,
        model_url: str,
        model_name: str,
        prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 8000,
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
        prompt : str
            Prompt sent together with the image
        temperature : float
            Sampling temperature
        max_tokens : int
            Maximum number of tokens in the response
        api_key : Optional[str]
            Key for the API, if the server requires one
        """
        self.client = OpenAI(
            base_url=model_url, api_key=api_key or "placeholder"
        )
        self.model_name = model_name
        self.prompt = prompt
        self.temperature = temperature
        self.max_tokens = max_tokens

    def extract(self, image: ImageInput, label: str) -> Extraction:
        prompt = self.prompt
        if label in CATEGORIES:
            prompt += "\n\n" + CATEGORIES[label].prompt
        text = ask_vlm(
            self.client,
            self.model_name,
            prompt,
            image,
            self.temperature,
            self.max_tokens,
        )
        return Extraction(label=label, text=text)
