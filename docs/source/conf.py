# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


# -*- coding: utf-8 -*-

"""
File is execfile()d with the current directory set to its containing dir.

Note that not all possible configuration values are present in this file.

All configuration values have a default; values that are commented out
serve to show the default.

Updated documentation of the configuration options is available at
https://www.sphinx-doc.org/en/master/usage/configuration.html
"""

import os
import sys
from datetime import datetime
from os import environ

from antmicro_sphinx_utils.defaults import (
    antmicro_html,
    antmicro_latex,
    numfig_format,  # noqa: F401
)
from antmicro_sphinx_utils.defaults import (
    extensions as default_extensions,
)
from antmicro_sphinx_utils.defaults import (
    myst_enable_extensions as default_myst_enable_extensions,
)
from antmicro_sphinx_utils.defaults import (
    myst_fence_as_directive as default_myst_fence_as_directive,
)
from docstring_parser import parse
from sphinxcontrib import mermaid

sys.path.insert(0, os.path.abspath("../.."))

import llm_document_analysis.utils.typer_parse_docstring as parse_docstring  # noqa: E402
from llm_document_analysis.chat.commands.command_handler import (  # noqa: E402
    CommandHandler,
)
from llm_document_analysis.config import Config  # noqa: E402
from llm_document_analysis.extract.scraping import (  # noqa: E402
    Parser,
)

environ["JWT_SECRET"] = "secret"

from llm_document_analysis.website.backend import (  # noqa: E402
    ServerWithWorker,
    server_endpoints,
)
from llm_document_analysis.website.sessions import (  # noqa: E402
    REFRESH_KEY,
    SESSION_KEY,
    TOKEN_KEY,
)

app = ServerWithWorker(server_endpoints, config=Config({}))

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
# sys.path.insert(0, os.path.abspath('.'))


_original_figure_wrapper = mermaid.figure_wrapper


def figure_wrapper(directive, node, caption):
    """
    Figure wrapper ensuring that width of Mermaid diagrams is not constrained.
    """
    figure = _original_figure_wrapper(directive, node, caption)
    figure["width"] = "auto"
    return figure


mermaid.figure_wrapper = figure_wrapper

command_handle_help = "\n* " + "\n* ".join(
    CommandHandler(None, None).help().split("\n")[1:-2]
)

endpoints = "\n* " + "\n* ".join(
    map(
        lambda x: f"`{x[0][0]}{x[0][1]}` ({x[1][0].upper()}) - "
        f"{parse(getattr(app, x[1][1]).__doc__).short_description}\n"
        "  ```{eval-rst}\n"
        "  .. autofunction:: "
        f"llm_document_analysis.website.backend.ServerWithWorker.{x[1][1]}\n"
        "  ```",
        server_endpoints.endpoints.items(),
    )
)

parse_docstring.SKIP_PARSING = True

# -- General configuration ----------------------------------------------------

# General information about the project.
project = "LLM document analysis"
basic_filename = "llm-document-analysis"
authors = "Antmicro"
copyright = f"{authors}, {datetime.now().year}"

# The short X.Y version.
version = ""
# The full version, including alpha/beta/rc tags.
release = ""

# This is temporary before the clash
# between myst-parser and immaterial is fixed
sphinx_immaterial_override_builtin_admonitions = False

numfig = True

# If you need to add extensions just add to those lists
extensions = default_extensions + [
    "sphinx.ext.napoleon",
    "sphinx.ext.autosummary",
    "sphinxcontrib.typer",
]
myst_enable_extensions = default_myst_enable_extensions
myst_fence_as_directive = default_myst_fence_as_directive

myst_substitutions = {
    "project": project,
    "supported_parser_types": ", ".join(
        map(lambda x: f"`{x}`", Parser.list_types())
    ),
    "chat_help": command_handle_help,
    "endpoints": endpoints,
    "SESSION_KEY": SESSION_KEY,
    "TOKEN_KEY": TOKEN_KEY,
    "REFRESH_KEY": REFRESH_KEY,
}

myst_heading_anchors = 4

today_fmt = "%Y-%m-%d"

todo_include_todos = False

# -- Options for HTML output --------------------------------------------------

html_theme = "sphinx_immaterial"

html_last_updated_fmt = today_fmt

html_show_sphinx = False

html_static_path = ["_static"]

html_css_files = ("css/styles.css",)

(html_logo, html_theme_options, html_context) = antmicro_html()

html_title = project

(
    latex_elements,
    latex_documents,
    latex_logo,
    latex_additional_files,
) = antmicro_latex(basic_filename, authors, project)

napoleon_google_docstring = False
napoleon_use_rtype = False
autosummary_generate = True
mermaid_d3_zoom = True
mermaid_fullscreen = False
