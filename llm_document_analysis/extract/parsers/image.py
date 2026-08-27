"""Module containing the image parser."""

import base64
import io
from typing import Iterator

from openai import OpenAI

from llm_document_analysis.extract.formats import Extension, ParserResult
from llm_document_analysis.extract.parsers.base import Parser


class ImageParser(
    Parser,
    source_type="image",
    extensions=[Extension(text="png"), Extension(text="jpg")],
):
    """OpenAI API image parser."""

    def __init__(
        self,
        model_url: str,
        model_name: str,
        prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 8000,
    ) -> None:
        self.client = OpenAI(base_url=model_url, api_key="placeholder")
        self.model_name = model_name
        self.prompt = prompt
        self.temperature = temperature
        self.max_tokens = max_tokens

    def _prepare_content(self, raw: io.BufferedReader) -> str:
        return base64.b64encode(raw.read()).decode("utf-8")

    def _scrap(self, content: str) -> Iterator[ParserResult]:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {
                    "role": "system",
                    "content": self.prompt,
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": f"{self.prompt}",
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{content}"
                            },
                        },
                    ],
                },
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        messages = []
        for choice in response.choices:
            messages.append(choice.message.content or "")
        output_text = " ".join(messages)
        yield ParserResult(raw=output_text, headings=[])
