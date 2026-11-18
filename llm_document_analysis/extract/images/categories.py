# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing the image categories with their extraction prompts.
"""

from pydantic import BaseModel


class Category(BaseModel):
    """
    Kind of image with its own extraction instructions.

    Arguments
    ---------
    description : str
        Description telling the classifier what the category contains
    prompt : str
        Instructions added to the extraction prompt for the category
    """

    description: str
    prompt: str

