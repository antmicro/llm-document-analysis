# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module for configuration of testing process.
"""

from pathlib import Path
from typing import List

import pytest
from pytest import FixtureRequest

from llm_document_analysis.chat.history import HistoryEntry, RankedParagraph
from llm_document_analysis.extract.formats import (
    Document,
    Paragraph,
    StoredDocument,
)
from llm_document_analysis.extract.scraping import extract_context
from llm_document_analysis.utils.global_types import SourceTypes


def history_entry_samples() -> List[HistoryEntry]:
    """Get samples of `HistoryEntry`."""
    return [
        HistoryEntry(
            response="Kenning is a deep learning deployment "
            + "platform that aims to provide a unified API "
            + "for managing datasets, training models, "
            + "optimizing and compiling models for target "
            + "hardware, running models efficiently on target"
            + "devices, and evaluating model performance.",
            prompt="What is Kenning?",
            context="Kenning aims towards providing modular execution "
            + "blocks for:  * dataset management,  * model "
            + "training,  * model optimization and compilation "
            + "for a given target hardware,  * running models using "
            + "efficient runtimes on target device,  "
            + "* model evaluation and performance reports.",
            paragraphs=[
                RankedParagraph(
                    headings=["Kenning API", "Deployment API overview"],
                    sentences=[
                        "The green blocks represent the flow of "
                        + "input data passed to the model for inference.",
                        "The orange blocks represent the flow of "
                        + " model deployment, from training to"
                        + "inference on target device.",
                    ],
                    source="test-path1",
                    filename="test-name1",
                    query_score=0.99,
                    response_score=0.85,
                    doc_id=1,
                ),
            ],
            retrieval_time=1.789,
            llm_processing_time=2.123,
            total_time=3.95,
        ),
        HistoryEntry(
            response="What Raviewer is a software application designed "
            + "to visualize and analyze raw image data in various"
            + "color formats such as RGB, YUV, BAYER, or GRAYSCALE.",
            prompt="What is Raviewer?",
        ),
        HistoryEntry(
            response="Renode is an open-source embedded systems emulation "
            + "framework. It allows developers to create and test "
            + "embedded software on a simulated platform instead of "
            + "using real hardware.",
            prompt="What is Renode?",
            context="Renode is very well suited to be a part of an automated"
            + "tests scenario, e.g. run in the background on a CI "
            + "server. Renode is integrated with the Robot "
            + "Framework testing suite and provides user-friendly "
            + "scripts for running tests.",
        ),
    ]


@pytest.fixture
def prompt_samples() -> List[str]:
    """Get samples of prompts."""
    return [
        "What is Alkali?",
        "What is Kenning?",
        "What is Kenning-pipeline-manager?",
        "What is Raviewer?",
        "What is Renode?",
    ]


def document_samples() -> List[Document]:
    """
    Returns document samples.

    Returns
    -------
    List[Document]
        Document samples
    """
    return [
        Document(
            path="/kenning/kenning-api.txt",
            source_type=SourceTypes.SPHINX_TEXT,
            entries=[
                Paragraph(
                    headings=["Kenning API", "Deployment API overview"],
                    sentences=[
                        "The green blocks represent the flow of "
                        + "input data passed to the model for inference.",
                        "The orange blocks represent the flow of "
                        + " model deployment, from training to"
                        + "inference on target device.",
                    ],
                ),
                Paragraph(
                    headings=["KenningFlow", "Data flow reporting"],
                    sentences=[
                        "It is responsible for validating all "
                        + "runners provided in a config file and"
                        + " their IO compatibility.",
                        "All variables used as input to a "
                        + "runner must be defined as a output"
                        + " of a runner that is placed before that runner.",
                    ],
                ),
            ],
        ),
        Document(
            path="/alkali/memory-map.txt",
            source_type=SourceTypes.SPHINX_TEXT,
            entries=[
                Paragraph(
                    headings=["Memory Map", "PCIe and NVMe Cores"],
                    sentences=[
                        "Location of PCIe and NVMe cores in "
                        + "memory map is set in Vivado design "
                        + "located in alkali-csd-hw/tree/main/vivado.",
                        "After making changes to their "
                        + "addresses you need to adjust "
                        + "nvme.overlay for RPU firmware"
                        + " to contain correct base addresses.",
                    ],
                ),
                Paragraph(
                    headings=["Memory Map", "Ramdisk area"],
                    sentences=[
                        "Ramdisk is also located in the main "
                        + "memory and is shared between Linux "
                        + "on the APU and Zephyr on the RPU.",
                        "For RPU it is defined in nvme.overlay"
                        + 'as "sram1".',
                    ],
                ),
            ],
        ),
    ]


@pytest.fixture()
def stored_documents() -> List[StoredDocument]:
    """Get samples of stored documents."""
    docs = document_samples()
    return [
        docs[0].to_stored(hash="test_hash1", in_context=True),
        docs[1].to_stored(hash="test_hash2", in_context=False),
    ]


@pytest.fixture()
def document_batch(request) -> List[Document]:
    """Scraps the documentation `sphinx_text` files."""
    sources = f"{request.param}/docs/build/text/**/*.txt"
    return list(extract_context([sources], SourceTypes.SPHINX_TEXT))


@pytest.fixture
def documents() -> List[Document]:
    """
    Fixture for documents.
    """
    return document_samples()


def pytest_addoption(parser):
    """Add pytest options."""
    parser.addoption("--pdf-dir")
    parser.addoption("--pdf-new-reference")
    parser.addoption("--pdf-save-images", action="store_true")
    parser.addoption("--pdf-reference")
    parser.addoption("--pdf-model-dir")


@pytest.fixture(scope="session")
def pdf_directory(request: FixtureRequest) -> Path:
    """Returns path with test PDFs."""
    return Path(request.config.getoption("--pdf-dir"))
