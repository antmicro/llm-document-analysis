# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module for running evaluation on the system.
"""

from llm_document_analysis.cli import create_group_and_app
from llm_document_analysis.evaluation import inference, judge, plots

group, app = create_group_and_app(
    inference.__name__, judge.__name__, plots.__name__
)

if __name__ == "__main__":
    app()
