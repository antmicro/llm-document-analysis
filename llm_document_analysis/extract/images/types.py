# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing data types passed between image pipeline stages.
"""

from pydantic import BaseModel


class ImageInput(BaseModel):
    """
    Image passed through the pipeline.

    Arguments
    ---------
    data : bytes
        Raw image bytes
    format : str
        Format the image is in
    """

    data: bytes
    format: str


class Classification(BaseModel):
    """
    Result of image classification.

    Arguments
    ---------
    label : str
        Predicted class label
    score : float
        Confidence of the prediction
    """

    label: str
    score: float


class Extraction(BaseModel):
    """
    Text extracted from an image.

    Arguments
    ---------
    label : str
        Class label the extraction was performed for
    text : str
        Extracted text
    """

    label: str
    text: str
