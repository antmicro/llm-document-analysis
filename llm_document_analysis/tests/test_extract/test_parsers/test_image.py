# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module for testing `image.py`.
"""

from pathlib import Path
from typing import Iterator
from unittest.mock import MagicMock, patch

import pytest

from llm_document_analysis.config import Config
from llm_document_analysis.extract.formats import ParserResult
from llm_document_analysis.extract.parsers import Parser

CONFIG = """
[parsers.image]
classifier = "StaticClassifier"
extractor = "PromptExtractor"

[image.classifier.staticclassifier]
label = "pinout"

[image.extractor.promptextractor]
model_url = "http://127.0.0.1:8000/v1/"
model_name = "vlm"
prompt = "Describe the image."
"""


@pytest.fixture()
def client() -> Iterator[MagicMock]:
    """
    Mocks the OpenAI client used by the prompt extractor.

    Yields
    ------
    MagicMock
        Mocked client returning "a pinout"
    """
    with patch(
        "llm_document_analysis.extract.images.extractors.OpenAI"
    ) as openai:
        client = openai.return_value
        response = client.chat.completions.create.return_value
        response.choices = [MagicMock()]
        response.choices[0].message.content = "a pinout"
        yield client


@pytest.mark.parametrize("source_type", ["image", "auto"])
def test_parse_image(client: MagicMock, tmp_path: Path, source_type: str):
    """
    Tests that an image goes through the pipeline configured from TOML.

    Parameters
    ----------
    client : MagicMock
        Mocked OpenAI client
    tmp_path : Path
        Temporary directory for the image
    source_type : str
        Parser used for the image
    """
    image = tmp_path / "pins.jpg"
    image.write_bytes(b"image")

    parser = Parser.get(source_type, Config.from_toml_str(CONFIG))
    results = list(parser(str(image)))

    assert results == [ParserResult(raw="a pinout", headings=[])]
    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "vlm"
    content = kwargs["messages"][0]["content"]
    assert content[0]["text"] == "Describe the image."


def test_unknown_stage():
    """
    Tests that an unknown stage name raises an error.

    Parameters
    ----------
    client : MagicMock
        Mocked OpenAI client
    """
    config = Config.from_toml_str('[parsers.image]\nclassifier = "missing"')
    with pytest.raises(ValueError, match="Unknown classifier 'missing'"):
        Parser.get("image", config)
