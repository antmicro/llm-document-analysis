# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module containing the PDF parser."""

from io import BufferedReader
from pathlib import Path
from typing import Any, Iterator

import tqdm

from llm_document_analysis.extract.formats import (
    Extension,
    ParserException,
    ParserResult,
)
from llm_document_analysis.extract.parsers.base import Parser


class PDFParser(Parser, source_type="pdf", extensions=[Extension(text="pdf")]):
    """Layoutanalyzer-based PDF parser."""

    def __init__(self, model_dir: Path = None) -> None:
        """
        Parameters
        ----------
        model_dir : Path
            Path to the model directory.

        Raises
        ------
        ValueError
            When `model_dir` is missing.
        """
        if model_dir is None:
            raise ValueError("--parsers-pdf-model-dir should be provided")

        self.model_dir = Path(model_dir).resolve()

        self.parser = self._prepare_parser()
        self.collector = self._prepare_collector()

    def _prepare_content(self, raw: BufferedReader) -> Any:
        from pdfminer.pdftypes import PDFException

        from llm_document_analysis.layoutanalyzer.page import PDFPlumberPage

        try:
            return PDFPlumberPage.from_file(raw)
        except PDFException as error:
            raise ParserException(str(error))

    def _prepare_parser(self):
        from llm_document_analysis.layoutanalyzer import Parser
        from llm_document_analysis.layoutanalyzer.detector import (
            ChainDetector,
            DispatchDetector,
            DiTDetector,
            DropDetector,
            FigureDetection,
            ForwardDetector,
            PDFPlumberLineDetector,
            PDFPlumberTableRowDetector,
            PDFPlumberTextDetector,
            TableCellDetector,
        )
        from llm_document_analysis.layoutanalyzer.detector.postprocessors import (  # noqa: E501
            ColumnSorter,
            OverlapFilter,
        )

        p = Parser(
            ChainDetector(
                DiTDetector(
                    str(
                        self.model_dir
                        / "config/maskrcnn/maskrcnn_dit_base.yaml"
                    ),
                    str(self.model_dir / "publaynet_dit-b_mrcnn.pth"),
                    postprocessors=[
                        OverlapFilter([FigureDetection]),
                        ColumnSorter(),
                    ],
                    resolution=96,
                ),
                DispatchDetector(
                    ChainDetector(
                        PDFPlumberTableRowDetector(
                            table_settings={
                                "vertical_strategy": "lines",
                                "horizontal_strategy": "lines",
                            },
                            line_detector=PDFPlumberLineDetector(),
                        ),
                        TableCellDetector(),
                    ),
                    DropDetector([FigureDetection]),
                    # DropDetector(),
                    ForwardDetector(),
                ),
                PDFPlumberLineDetector(merge_threshold=0.1),
                PDFPlumberTextDetector(),
            )
        )

        return p

    def _prepare_collector(self):
        from llm_document_analysis.layoutanalyzer.mergers import Collector

        return Collector.create_default()

    def _scrap(self, content: Any) -> Iterator[ParserResult]:
        from pdfminer.pdftypes import PDFException

        for page in tqdm.tqdm(content):
            try:
                root = self.parser.parse(page)
                for element in self.collector.collect(root).content:
                    yield ParserResult(raw=element.text, headings=[])
            except (PDFException, ValueError) as error:
                raise ParserException(str(error))
