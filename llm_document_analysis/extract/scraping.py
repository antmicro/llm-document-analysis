# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with functions used for extracting content from files.
"""

import urllib
import uuid
from glob import glob
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Union

import requests

from llm_document_analysis.config import Config
from llm_document_analysis.extract.formats import (
    Document,
    Paragraph,
    ParserException,
)
from llm_document_analysis.extract.parsers import Parser
from llm_document_analysis.utils.global_types import SourceTypes
from llm_document_analysis.utils.logger import Logger


def ensure_nltk_corpus(name: str = "tokenizers/punkt"):
    """
    Checks if NLTK corpus for sentence tokenizer is available
    and downloads it.

    Parameters
    ----------
    name : str
        Name of the corpus
    """
    import nltk

    try:
        # Resources required for sentence tokenizer
        nltk.data.find(name)
    except LookupError:
        Logger.warning(
            "Required NLTK corpus is missing, downloading 'punkt'..."
        )
        nltk.download("punkt")


def expand_patterns(patterns: List[str]) -> List[Path]:
    """
    Expands file patterns.

    Parameters
    ----------
    patterns : List[str]
        Patterns to expand

    Returns
    -------
    List[Path]
        A list of expanded sources
    """
    result_sources = []
    for source in patterns:
        result_sources.extend(map(Path, glob(source, recursive=True)))
    return result_sources


def download_files(urls: List[str], download_dir: Path | str) -> List[Path]:
    """
    Fetch documents from given list of urls to a given directory.

    Parameters
    ----------
    urls: List[str]
        URLs to fetch
    download_dir: Path | str
        Directory to which files will be downloaded

    Returns
    -------
    List[Path]
        A list of path to downloaded files

    """
    downloaded = []

    if type(download_dir) is str:
        download_dir = Path(download_dir)

    try:
        download_dir.mkdir(exist_ok=True, parents=True)
    except Exception as e:
        Logger.warn(f"Failed to create {download_dir}: {e}")

    for url in urls:
        split_result = urllib.parse.urlsplit(url)
        if split_result.hostname == "" or split_result.hostname is None:
            Logger.warn(f"Could not find hostname in {url}. Skipping.")
            continue

        if split_result.path == "" or split_result.path is None:
            filename = uuid.uuid4().hex + ".pdf"
            Logger.info(
                f"Could not find filename in {url}. "
                f"Random name was assigned: {filename}."
            )
        else:
            filename = split_result.path.split("/")[-1]

        filepath = download_dir / filename

        try:
            response = requests.get(url, timeout=30, stream=True)
        except requests.RequestException as e:
            Logger.warn(f"Request failed: {e}. Skipping.")
            continue

        if response.status_code != 200:
            Logger.warn(
                f"Failed to fetch {url} with status code"
                f"HTTP{response.status_code}. Skipping."
            )
            continue

        Logger.info(f"Downloading {url} as {filepath}")
        with open(filepath, "wb") as f:
            for chunk in response.iter_content(chunk_size=128):
                f.write(chunk)

        Logger.info(f"Successfully downloaded {filename}")

        downloaded.append(filepath)

    return downloaded


def parse_file(
    path: str,
    type: SourceTypes,
    sentence_tokenizer: Optional[Callable[[str], List[str]]] = None,
    ensure_nltk: bool = True,
    config: Config = None,
) -> Document:
    """
    Parses the file and returns composed Document.

    Parameters
    ----------
    path : str
        Path to the file
    type : SourceTypes
        Type of the file
    sentence_tokenizer : Optional[Callable[[str], List[str]]]
        Function dividing text into sentences
    ensure_nltk : bool
        Checks if NLTK corpus for sentence tokenizer is available
        and downloads it.
    config : Config
        Configuration.

    Returns
    -------
    Document
        Composed document

    Raises
    ------
    ParserException
        Raised when parsing fails or content is empty
    """
    if sentence_tokenizer is None:
        from nltk.tokenize import sent_tokenize

        sentence_tokenizer = sent_tokenize

    if ensure_nltk:
        ensure_nltk_corpus()

    paragraphs = []
    parser = Parser.get(type.value, config)

    for res in parser(path):
        if not res.raw.strip():
            continue

        paragraphs.append(
            Paragraph(
                headings=res.headings,
                sentences=[res.raw],
                page=res.page,
                bbox=res.bbox,
            )
        )

    if not paragraphs:
        msg = f"Could not parse file {path} of type {type.value}"
        raise ParserException(msg)

    return Document(
        path=path,
        source_type=SourceTypes(parser.source_type),
        entries=paragraphs,
    )


def extract_context(
    file_patterns: Union[str, List[str]],
    type: SourceTypes,
    sentence_tokenizer: Optional[Callable[[str], List[str]]] = None,
    config: Config = None,
) -> Iterator[Document]:
    """
    Extracts content from files matching given glob patterns,
    divides it into paragraphs and sentences.

    Parameters
    ----------
    file_patterns : Union[str, List[str]]
        One or many glob patterns
    type : SourceTypes
        Type associated with parser which should be used
    sentence_tokenizer : Optional[Callable[[str], List[str]]]
        Function dividing text into sentences
    config : Config
        Configuration containing parameters for parsers

    Yields
    ------
    Document
        Information about found file with its content
    """
    if sentence_tokenizer is None:
        from nltk.tokenize import sent_tokenize

        sentence_tokenizer = sent_tokenize

    if isinstance(file_patterns, str):
        file_patterns = [file_patterns]

    ensure_nltk_corpus()

    for path in expand_patterns(file_patterns):
        try:
            yield parse_file(
                str(path),
                type,
                sentence_tokenizer,
                ensure_nltk=False,
                config=config,
            )
        except ParserException as error:
            Logger.warning(error)
