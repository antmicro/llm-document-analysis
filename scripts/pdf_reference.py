# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module for creating PDF reference."""
from pathlib import Path
from typing import Annotated, List

from typer import BadParameter

from llm_document_analysis.cli import (
    CLICommand,
    config_option_skip_non_existing,
    create_app,
)
from llm_document_analysis.config import Config
from llm_document_analysis.extract.scraping import expand_patterns
from llm_document_analysis.utils.logger import Logger
from llm_document_analysis.utils.pdf import (
    PDFParser,
    collect_text,
    create_reference,
    parse_pages,
)


@CLICommand([type(Logger)])
def pdf_reference(
    sources: List[str],
    out_dir: Path = Path("pdf_reference"),
    save_images: bool = True,
    config: Annotated[
        Config, config_option_skip_non_existing
    ] = "llm-analysis.toml",
):
    """
    Creates PDF reference.

    Parameters
    ----------
    sources : List[str]
        List of glob patterns to find matching files
    out_dir : Path
        Directory to store reference
    save_images : bool
        Whether images should be saved
    config : Annotated[Config, config_option_skip_non_existing]
        Configuration

    Raises
    ------
    BadParameter
        Raised when model_dir is not correct
    """
    Logger.setLevel(config.get(type(Logger)).get("verbosity", "WARN"))

    model_dir = config.get(PDFParser).get("model_dir")
    if model_dir is None:
        raise BadParameter(message="Missing 'model_dir' for PDFParser")

    if not Path(model_dir).is_dir():
        raise BadParameter(message=f"Invalid directory: {model_dir}")

    out_dir.mkdir(exist_ok=True, parents=True)
    selected_pdfs = expand_patterns(sources)
    Logger.info(f"Selected PDFs: {selected_pdfs}")
    for source in selected_pdfs:
        parser = PDFParser(model_dir=model_dir)
        parsed = parse_pages(parser, source)
        name = Path(source).name.rpartition(".")[0]
        create_reference(name, parsed, out_dir, save_images)
        collect_text(parser, name, parsed, out_dir)


app = create_app(__name__)

if __name__ == "__main__":
    app()
