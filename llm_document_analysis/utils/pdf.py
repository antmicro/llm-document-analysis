# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing utility for PDF reference creation.
"""

import importlib
import json
from collections import defaultdict
from pathlib import Path

from llm_document_analysis.layoutanalyzer.detector.any import RootDetection
from llm_document_analysis.layoutanalyzer.detector.base import Detection

if not importlib.util.find_spec("detectron2"):
    raise RuntimeError("Detectron2 is required by PDFParser")

from llm_document_analysis.extract.parsers import PDFParser  # noqa: E402
from llm_document_analysis.layoutanalyzer.page import (  # noqa: E402
    BBox,
    PDFPlumberPage,
)


def parse_pages(
    parser: PDFParser, path: Path
) -> list[tuple[PDFPlumberPage, RootDetection]]:
    """
    Parses pages layout.

    Parameters
    ----------
    parser : PDFParser
        Parser to use
    path : Path
        Path to the PDF

    Returns
    -------
    list[tuple[PDFPlumberPage, RootDetection]]
        A list of pages and detected layouts
    """
    from tqdm import tqdm

    pages = PDFPlumberPage.from_file(path)

    bboxes = []

    for page in tqdm(pages, desc=f"Parsing {path}"):
        bboxes.append(parser.parser.parse(page))

    return list(zip(pages, bboxes))


def root_bboxes(root: Detection) -> dict[str, list[dict]]:
    """
    Converts detection into a dictionary.

    The result is of the following pattern:
    {
        "detection_name": [
            {
                "score": **score**,
                "bbox": **bbox**,
            }
        ]
    }

    Parameters
    ----------
    root : Detection
        Detection to convert

    Returns
    -------
    dict[str, list[dict]]
        Converted detection
    """
    bboxes = defaultdict(list)
    for child in root:
        bboxes[child.__class__.__name__].append(
            {
                "score": child.score,
                "bbox": tuple(child.bbox),
            }
        )
    return bboxes


def create_reference(
    name: str,
    parsed: list[tuple[PDFPlumberPage, RootDetection]],
    out_dir: Path,
    save_images: bool,
):
    """
    Creates reference from parsed PDF.

    Parameters
    ----------
    name : str
        Name of the PDF
    parsed : list[tuple[PDFPlumberPage, RootDetection]]
        Page with its detected layout
    out_dir : Path
        Directory to store reference
    save_images : bool
        Whether images should be saved
    """
    for i, (page, root) in enumerate(parsed):
        children = root_bboxes(root)

        for det_name, bboxes in children.items():
            doc_dir = out_dir / name / det_name
            doc_dir.mkdir(exist_ok=True, parents=True)

            im_filename = doc_dir / f"{i + 1}.jpg"
            json_filename = doc_dir / f"{i + 1}.json"

            if bboxes:
                if save_images:
                    page.save(
                        f=im_filename,
                        bboxes=[BBox(*bbox["bbox"]) for bbox in bboxes],
                    )

            with open(json_filename, "w") as f:
                json.dump(bboxes, f)

        doc_dir = out_dir / name / "all"
        doc_dir.mkdir(exist_ok=True, parents=True)
        im_filename = doc_dir / f"{i + 1}.jpg"

        if save_images:
            page.save(
                f=im_filename,
                bboxes=[
                    [BBox(*bbox["bbox"]) for bbox in child]
                    for child in children.values()
                ],
            )

        doc_dir = out_dir / name / "all_layers"
        doc_dir.mkdir(exist_ok=True, parents=True)
        im_filename = doc_dir / f"{i + 1}.jpg"

        if save_images:
            page.save(
                f=im_filename,
                bboxes=[
                    [det.bbox for det in layer] for layer in root.get_layers()
                ],
            )


def collect_text(
    parser: PDFParser,
    name: str,
    parsed: list[tuple[PDFPlumberPage, RootDetection]],
    out_dir: Path,
):
    """
    Collects and saves text from pages.

    Parameters
    ----------
    parser : PDFParser
        Parser to use
    name : str
        Name of the PDf
    parsed : list[tuple[PDFPlumberPage, RootDetection]]
        Page with its detected layout
    out_dir : Path
        Directory to store text
    """
    doc_dir = out_dir / name / "collected"
    doc_dir.mkdir(exist_ok=True, parents=True)

    for i, (_, root) in enumerate(parsed):
        txt = parser.collector.collect(root).text

        txt_filename = doc_dir / f"{i + 1}.txt"
        txt_filename.write_text(txt)
