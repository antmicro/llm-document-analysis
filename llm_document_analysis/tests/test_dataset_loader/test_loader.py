# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module contains tests checking validity of YAML loader implementation.
"""

import re
from importlib.resources import files
from pathlib import Path
from typing import Optional

import pytest

from llm_document_analysis import tests
from llm_document_analysis.extract.formats import Document
from llm_document_analysis.tests import test_dataset_loader
from llm_document_analysis.utils.dataset.loader import DatasetLoader
from llm_document_analysis.utils.dataset.strategies import (
    SourceRegex,
    SourceRegexRecursive,
    Strategy,
)


@pytest.fixture
def basepath() -> Path:
    """Provide basepath to configure loader."""
    return files(tests) / "test_dataset_loader"


@pytest.fixture
def dataset_name() -> str:
    """Provide the name of the test dataset."""
    return "test_dataset"


@pytest.fixture
def config_path() -> Path:
    """Provide path to a YAML configuration file for DatasetLoader."""
    filename = "dataset_config.yaml"
    return files(test_dataset_loader) / filename


@pytest.fixture
def simple_example_path() -> Path:
    """Provide path to `simple_example.md`."""
    filename = "simple_example.md"
    return (files(test_dataset_loader) / filename).resolve()


@pytest.fixture
def complex_example_path() -> Path:
    """Provide path to complex Markdown example from a real docs."""
    filename = "complex_example.md"
    return (files(test_dataset_loader) / filename).resolve()


@pytest.fixture
def loader_without_chosen_dataset(basepath, config_path) -> DatasetLoader:
    """Provide a DatasetLoader instance without any dataset chosen."""
    p = DatasetLoader(basepath=basepath)
    p.add_source(config_path)
    return p


@pytest.fixture
def loader(loader_without_chosen_dataset, dataset_name) -> DatasetLoader:
    """Provide a DatasetLoader ready to be used."""
    p = loader_without_chosen_dataset
    p.current_dataset = dataset_name
    return p


def test_loading_basic_info_of_item(loader: DatasetLoader):
    """Test if an item is parsed correctly."""
    item = next(loader.parse(SourceRegex()))

    assert item.question == "What is your favourite C++ compiler?"
    assert item.answer == "My favourite C++ compiler is gcc."
    assert isinstance(
        item.sources, list
    ), "loader should return a list of Document instances."


@pytest.mark.parametrize(
    "index,paragraph_title",
    [
        (0, "Calculate embeddings"),
        (1, "Extract data"),
        (2, "Define new reranker"),
    ],
)
def test_loading_paragraph_titles(
    index: int, paragraph_title: str, loader: DatasetLoader
):
    """
    Test if paragraph titles are parsed correctly from a YAML configuration
    file.
    """
    item = next(loader.parse(SourceRegex()))
    sources = list(item.sources)
    paragraphs = list(sources[0].entries)

    assert paragraphs[index].headings[0] == paragraph_title


def test_not_selecting_dataset_raises_an_error(loader_without_chosen_dataset):
    """Test if using loader without chosen dataset raises an error."""
    with pytest.raises(ValueError):
        next(loader_without_chosen_dataset.parse(SourceRegex()))


@pytest.mark.parametrize(
    "paragraph_title,paragraph_content",
    [
        ("Paragraph 1", "This is my paragraph 1. Nesting level 1."),
        ("Paragraph 2", "This is my paragraph 2. Nesting level 2."),
        ("Paragraph 3", "This is my paragraph 3. Nesting level 2."),
        ("Paragraph 6", "This is my paragraph 6. Nesting level 1."),
    ],
)
def test_loading_simple_markdown(
    paragraph_title: str,
    paragraph_content: str,
    loader: DatasetLoader,
    simple_example_path: Path,
):
    """Test if the Markdown file `simple_example.md` is loaded correctly."""
    document_path = simple_example_path

    document = find_document(loader, document_path)
    assert document, (
        f"Document `{document_path}` was not found. " "It is a loader's issue."
    )

    paragraph = find_paragraph(document, paragraph_title)
    assert paragraph, (
        f"Paragraph `{paragraph_title}` was not found."
        " It is a loader's issue."
    )

    assert paragraph.format() == paragraph_content, (
        "Paragraph content is not matching. "
        "It was loaded incorrectly by the loader."
    )


def find_document(
    loader: DatasetLoader,
    document_path: Path,
    strategy: Strategy = SourceRegex(),
) -> Optional[Document]:
    """Find the document in the loader's output."""
    for item in loader.parse(strategy):
        for document in item.sources:
            if Path(document.path).resolve() == document_path:
                return document


def find_paragraph(document: Document, paragraph_title: str):
    """Find the paragraph by title in the document."""
    for paragraph in document.entries:
        print("Paragraph title is:", paragraph.headings[0])
        if paragraph.headings[0] == paragraph_title:
            return paragraph
    return None


@pytest.mark.parametrize(
    "paragraph_title,paragraph_content",
    [
        (
            "Paragraph 1",
            (
                "This is my paragraph 1. Nesting level 1. ## Paragraph 2\n"
                "This is my paragraph 2. Nesting level 2. ## Paragraph 3\n"
                "This is my paragraph 3. Nesting level 2. ### Paragraph 4\n"
                "This is my paragraph 4. Nesting level 3. ## Paragraph 5\n"
                "This is my paragraph 5. Nesting level 2."
            ),
        ),
        (
            "Paragraph 3",
            "This is my paragraph 3. Nesting level 2. ### Paragraph 4\n"
            "This is my paragraph 4. Nesting level 3.",
        ),
        ("Paragraph 5", "This is my paragraph 5. Nesting level 2."),
        ("Paragraph 6", "This is my paragraph 6. Nesting level 1."),
    ],
)
def test_loading_simple_markdown_recursively(
    paragraph_title: str,
    paragraph_content: str,
    loader: DatasetLoader,
    simple_example_path: Path,
):
    """
    Test if recursively loading examples from `simple_example.md`
    work as expected.
    """
    document_path = simple_example_path

    document = find_document(loader, document_path, SourceRegexRecursive())
    assert document, (
        f"Document `{document_path}` was not found. " "It is a loader's issue."
    )

    paragraph = find_paragraph(document, paragraph_title)
    assert paragraph, (
        f"Paragraph `{paragraph_title}` was not found."
        " It is a loader's issue."
    )

    assert paragraph.format() == paragraph_content, (
        "Paragraph content is not matching. "
        "It was loaded incorrectly by the loader."
    )


def test_loading_complex_markdown_recursively(
    complex_example_path: Path,
    loader: DatasetLoader,
):
    """Test if loading a complex dataset from project's documentation works."""
    paragraph_title = "Calculate embeddings"
    paragraph_content = (
        "To increase accuracy of retrieved paragraphs, {{project}}"
        " calculates two types of embeddings: dense (representing"
        " the meaning of the sentence) and sparse (focusing on"
        " keywords similarity). Both are generated at the same"
        " time by the [BGE-M3 model](https://huggingface.co/BAAI/bge-m3)"
        " for each sentence. ### Define new encoder\n\nThe new encoder"
        " should extend the `Encoder` class:\n\n```{eval-rst}\n.."
        " autoclass:: llm_document_analysis.retrieval.encoders.base."
        "Encoder\n  :members: encode\n```"
    )

    document_path = complex_example_path

    document = find_document(loader, document_path, SourceRegexRecursive())
    assert document, (
        f"Document `{document_path}` was not found. " "It is a loader's issue."
    )

    paragraph = find_paragraph(document, paragraph_title)
    assert paragraph, (
        f"Paragraph `{paragraph_title}` was not found."
        " It is a loader's issue."
    )

    assert paragraph.format() == paragraph_content, (
        "Paragraph content is not matching. "
        "It was loaded incorrectly by the loader."
    )


@pytest.mark.parametrize(
    "selector,line,matched",
    [
        ("Header", "### Header\n", True),
        ("", "#1 #2 #3 Go!\n", False),
        ("I forgot newline, oh no!", "## I forgot newline, oh no!", False),
        (
            "My head3r w1th numb3rs 4and s0 0n",
            "### My head3r w1th numb3rs 4and s0 0n\n",
            True,
        ),
        ("non-existent", "# Correct header but not matching selector", False),
    ],
)
def test_matching_opening_heading(selector: str, line: str, matched: bool):
    """Test if heading and non-headings are classfied correctly."""
    pattern = SourceRegex._get_opening_pattern(selector)
    matching = re.search(pattern, line)

    is_found = matching is not None
    assert is_found == matched, (
        f"Pattern `{pattern}`. "
        f"matches? {is_found}; should match? {matched}."
    )
