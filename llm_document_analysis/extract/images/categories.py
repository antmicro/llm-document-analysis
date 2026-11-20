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


RULES = (
    "Describe only what is drawn in this image, not what similar figures "
    "usually contain. List repeated elements one by one instead of only "
    "giving their count. Copy names, numbers, ranges and indices as "
    "printed. When a label looks misprinted, give it as printed and the "
    "text it most likely stands for. Mention line styles, colors and "
    "shading, and what they mark."
)

CATEGORIES = {
    "bit-field": Category(
        description="register map or table of bit fields with addresses",
        prompt=(
            "Write one row for each register: address, register name, "
            "then its fields from the most to the least significant bit, "
            "including bits that are 0, reserved or unused. Keep a field "
            "that spans several bits as one entry with its bit range, "
            "e.g. 'bits 15-12: MODE', read from the columns where the "
            "cell starts and ends. Then list the value ranges, encodings "
            "and footnotes. " + RULES
        ),
    ),
    "block-diagram": Category(
        description="blocks of a system or chip connected by lines",
        prompt=(
            "First list every block with the region or group it is drawn "
            "in and its position in the image. Then list every connection "
            "on its own line as 'A -> B: label', with the direction, bus "
            "width and signal names. When a line splits, list every "
            "endpoint. Copy the figure number, title and caption. " + RULES
        ),
    ),
    "nn-architecture": Category(
        description="neural network layers, feature maps and operations",
        prompt=(
            "List every layer or feature map in order with its type, "
            "channel count, spatial size, kernel size and stride. Explain "
            "the meaning of each arrow type from the legend. List every "
            "skip, copy or merge connection with the exact sizes at both "
            "ends and the size after cropping or concatenation. " + RULES
        ),
    ),
    "pinout": Category(
        description="chip package or connector with numbered pins",
        prompt=(
            "Name the package and its orientation. For each side of the "
            "package, list the pins in order as 'number: name: function'. "
            "List every other component drawn around the package with its "
            "reference designator, value and the pins it connects to. " + RULES
        ),
    ),
    "protocol-sequence": Category(
        description="timing diagram or sequence of bus transactions",
        prompt=(
            "List the events in time order as numbered steps, one step "
            "for each box, even when the same box repeats. For each step, "
            "give its shading or color, who drives it, the signal or field "
            "name and the exact bit values, read bit by bit. Include start "
            "and stop conditions, acknowledgements and the timing labels. "
            + RULES
        ),
    ),
    "schematic": Category(
        description="electrical circuit schematic with components",
        prompt=(
            "List every component with its reference designator, type "
            "and value. Then list every net with its name and all the "
            "component pins it connects, including power, ground and "
            "connector pins. " + RULES
        ),
    ),
}
