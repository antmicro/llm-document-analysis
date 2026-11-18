# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing the request sending an image to a VLM.
"""

import base64

from openai import OpenAI

from llm_document_analysis.extract.images.types import ImageInput


def ask_vlm(
    client: OpenAI,
    model_name: str,
    prompt: str,
    image: ImageInput,
    temperature: float,
    max_tokens: int,
) -> str:
    """
    Sends the prompt together with the image to the VLM.

    Parameters
    ----------
    client : OpenAI
        Client of the VLM server
    model_name : str
        Name of the model
    prompt : str
        Prompt sent together with the image
    image : ImageInput
        Image sent to the model
    temperature : float
        Sampling temperature
    max_tokens : int
        Maximum number of tokens in the response

    Returns
    -------
    str
        Response of the model
    """
    mime = "jpeg" if image.format == "jpg" else image.format
    encoded = base64.b64encode(image.data).decode("utf-8")
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/{mime};base64,{encoded}"
                        },
                    },
                ],
            },
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return " ".join(
        choice.message.content or "" for choice in response.choices
    )
