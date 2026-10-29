# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing image extractors.
"""

import base64
from abc import ABC, abstractmethod
from typing import Optional

from openai import OpenAI

from llm_document_analysis.extract.images.base import ImagePipelineStage
from llm_document_analysis.extract.images.types import Extraction, ImageInput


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
    """Describes the image with prompt to a VLM."""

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
        mime = "jpeg" if image.format == "jpg" else image.format
        encoded = base64.b64encode(image.data).decode("utf-8")
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": self.prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/{mime};base64,{encoded}"
                            },
                        },
                    ],
                },
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        text = " ".join(
            choice.message.content or "" for choice in response.choices
        )
        return Extraction(label=label, text=text)
