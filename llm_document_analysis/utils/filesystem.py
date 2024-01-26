# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module for utilities to manipulate on filesystem, which includes creating files
in different formats.
"""
import random
import string
from enum import Enum
from pathlib import Path


class _FileType(Enum):
    SPHINX_TEXT = "a Sphinx Text"
    HTML = "an HTML"
    RAW = "a text file"


def create_html_file(filename: Path | str, content: str = "") -> Path:
    """
    Create an HTML file at the specified location with the given content.

    Parameters
    ----------
    filename : Path | str
        Path to the file to be created.
    content : str, optional
        Content of the file. If `content` is empty, it will be filled
        with example HTML content.

    Returns
    -------
    Path
        The canonical and absolute path to the newly created file.
    """
    if not content:
        content = """
            <html><head></head><body>
            <h1>Example document</h1>
            <p>The best website in the world!</p>
            </body></html>
            """
    return _create_file(filename, content, _FileType.HTML)


def create_sphinx_text_file(filename: Path | str, content: str = "") -> Path:
    """
    Create a Sphinx Text file in a given location and with a given content.

    Parameters
    ----------
    filename : Path | str
        Path to a file or only a filename that should be created.
    content : str
        Content of a file.  If it is empty, it will be filled
        with an example Sphinx text content.

    Returns
    -------
    Path
        Both canonical and absolute path to the newly created file.
    """
    if not content:
        content = """
            This is a paragraph.  It's quite
            short.

            This paragraph will result in an indented block of
            text, typically used for quoting other text.

            This is another one.
            """
    return _create_file(filename, content, _FileType.SPHINX_TEXT)


def create_text_file(filename: Path | str, content: str = "") -> Path:
    """
    Create a text file with a given filename and containing a given content.

    Parameters
    ----------
    filename : Path | str
        Path to a file or its name.
    content : str, optional
        Content of a file.

    Returns
    -------
    Path
        Path to created file.
    """
    if not content:
        content = "Example content of a text file."

    return _create_file(
        path=filename, content=content, file_type=_FileType.RAW
    )


def generate_random_filename(extension: str = "html") -> str:
    """
    Generate a random filename with an extension.

    Parameters
    ----------
    extension: str
        Extension of a file, without dot.

    Returns
    -------
    str
        Random legal filename.
    """
    size = random.randint(5, 15)
    alphabet = string.ascii_letters + string.digits
    characters = random.choices(population=alphabet, k=size)
    name = "".join(characters)
    return f"{name}.{extension}"


def _create_file(path: Path | str, content: str, file_type: _FileType) -> Path:
    """
    Create a file at the specified path with the given content.

    This function creates a new file of the specified type at the provided
    path.

    Parameters
    ----------
    path : Path | str
        The path where the file will be created. This can be a string or
        a `Path` object. The function will convert a string path to a
        `Path` object internally.

    content : str
        The content to be written to the file.

    file_type : _FileType
        An enumeration or type that specifies the type of file being created.
        This is used for error messages.

    Returns
    -------
    Path
        The absolute path to the newly created file, resolved to its canonical
        form.

    Raises
    ------
    FileNotFoundError
        Raised if the file could not be created, e.g., due to insufficient
        permissions or other issues that prevent file creation.

    FileExistsError
        Raised if a file already exists at the specified location, indicating
        that the creation of a new file cannot proceed.
    """
    if isinstance(path, str):
        path = Path(path)

    if path.exists():
        raise FileExistsError(
            f"File {path} already exits. "
            f"Cannot create {file_type.value} file here."
        )

    with open(path, "wt", encoding="utf-8") as fd:
        fd.write(content)

    if not path.exists():
        raise FileNotFoundError(
            f"Could not create {file_type.value} file under the path: {path}."
        )

    return path.resolve()
