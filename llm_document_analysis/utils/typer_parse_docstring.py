# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing parser which extracts information
from docstring for typer CLI.
"""

from typing import Annotated, Callable, _AnnotatedAlias, get_args

SKIP_PARSING = False


def parse_docstring(func: Callable) -> Callable:
    """
    Decorator extracting information from docstring
    and updates function docstrig and annotations.

    Parameters
    ----------
    func : Callable
        Decorated function

    Returns
    -------
    Callable
        Received function with updated annotations and docstring
    """
    from docstring_parser import parse
    from typer import Argument, Option

    if SKIP_PARSING:
        return func

    docstring = parse(func.__doc__)

    name_argument = {param.arg_name: param for param in docstring.params}

    arguments = len(func.__annotations__) - 1 - len(func.__defaults__ or [])
    for ix, (name, annotation) in enumerate(func.__annotations__.items()):
        if isinstance(annotation, _AnnotatedAlias):
            _, typer_info = get_args(annotation)
            if not typer_info.help:
                typer_info.help = name_argument[name].description
            continue
        elif name not in name_argument:
            continue

        func.__annotations__[name] = Annotated[
            annotation,
            (Argument if ix < arguments else Option)(
                help=name_argument[name].description
            ),
        ]

    func.__doc__ = "\n\n".join(
        [
            docstring.short_description,
            docstring.long_description if docstring.long_description else "",
        ]
    )
    return func
