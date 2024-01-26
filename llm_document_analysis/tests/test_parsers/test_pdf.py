"""Tests for PDF parser."""
import json
import logging
import pathlib

import pytest

from llm_document_analysis.tests import conftest

_ = pytest.importorskip(
    "detectron2", reason="Detectron2 is required by PDFParser"
)

from llm_document_analysis.extract.parsers import PDFParser  # noqa: E402
from llm_document_analysis.layoutanalyzer.page import BBox  # noqa: E402
from llm_document_analysis.utils.pdf import (  # noqa: E402
    collect_text,
    create_reference,
    parse_pages,
    root_bboxes,
)

loggers_to_silence = ["pdfminer", "pdfplumber", "PIL"]

for logger in map(logging.getLogger, loggers_to_silence):
    logger.setLevel("WARN")


@pytest.fixture(scope="class")
def parser(request):
    """Initialize parser."""
    if model_dir := request.config.option.pdf_model_dir:
        return PDFParser(model_dir=model_dir)

    pytest.skip(
        "Model wasn't specified. Use --pdf-model-dir.", allow_module_level=True
    )


@pytest.fixture(scope="class")
def out_dir(request):
    """Create directory for new reference."""
    if path := request.config.option.pdf_new_reference:
        path = pathlib.Path(path).resolve()
        path.mkdir(exist_ok=True, parents=True)
        return path

    pytest.skip(
        "Directory for new reference wasn't specified. "
        "Use --pdf-new-reference."
    )


@pytest.fixture(scope="class")
def ref_dir(request):
    """Directory containing reference."""
    if path := request.config.option.pdf_reference:
        doc_dir = pathlib.Path(path).resolve()
    else:
        pytest.skip(
            "Reference directory wasn't specified. Use --pdf-reference."
        )

    if not doc_dir.is_dir():
        pytest.skip(f"Invalid dir: {doc_dir}")

    return doc_dir


@pytest.fixture(scope="class")
def parsed(parser, request):
    """Parsed pages."""
    path = pathlib.Path(request.param)

    if not path.exists():
        pytest.skip(f"Invalid file: {path}")

    return parse_pages(parser, path)


def get_pdfs():
    """PDFs used for testing."""
    if not conftest.PDF_DIRECTORY:
        pytest.skip(
            "PDF directory wasn't set. Use --pdf-dir.", allow_module_level=True
        )
    pdf_dir = pathlib.Path(conftest.PDF_DIRECTORY)
    return [
        (path.name.rpartition(".")[0], path) for path in pdf_dir.glob("*.pdf")
    ]


@pytest.mark.parametrize("name,parsed", get_pdfs(), indirect=["parsed"])
class TestPDFParser:
    """PDF parser tests."""

    def test_create_reference(self, name, parsed, out_dir, request):
        save_images = request.config.option.pdf_save_images
        create_reference(name, parsed, out_dir, save_images)

    def test_table_against_reference(self, name, ref_dir, parsed):
        all_jsons = (ref_dir / name).glob("*/*.json")
        all_jsons = [
            json
            for json in all_jsons
            if "Detection" in json.relative_to(ref_dir / name).parts[0]
        ]
        used_jsons = []

        for i, (_, root) in enumerate(parsed):
            children = root_bboxes(root)

            for det_name, bboxes in children.items():
                doc_dir = ref_dir / name / det_name
                if not doc_dir.is_dir():
                    pytest.fail(f"Reference directory is missing '{doc_dir}'")

                ref_bboxes_filename = doc_dir / f"{i + 1}.json"
                used_jsons.append(ref_bboxes_filename)

                if not ref_bboxes_filename.exists():
                    pytest.fail(
                        f"Reference file is missing '{ref_bboxes_filename}'"
                    )

                ref_bboxes = json.loads(ref_bboxes_filename.read_text())

                new_bbox_list = [BBox(*bbox["bbox"]) for bbox in bboxes]
                ref_bbox_list = [BBox(*bbox["bbox"]) for bbox in ref_bboxes]

                for bbox in new_bbox_list:
                    ious = [bbox.iou(ref_bbox) for ref_bbox in ref_bbox_list]
                    iou = max(ious)
                    assert iou > 0.9

        if set(all_jsons) != set(used_jsons):
            pytest.fail("There were unused JSONs in the reference directory.")

    def test_collector(self, parser, name, parsed, out_dir):
        collect_text(parser, name, parsed, out_dir)
