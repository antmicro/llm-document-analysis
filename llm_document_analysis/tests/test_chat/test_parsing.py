"""
The module containing unit tests of the interactive chat's parser.
"""

import shlex
from argparse import ArgumentParser
from enum import Enum
from inspect import Parameter
from types import NoneType
from typing import Callable, Dict, List, Optional, Type, Union, get_origin

import pytest

from llm_document_analysis.chat.commands.parsing import (
    add_parse_argument,
    format_help,
    get_evaluation_function,
    get_type_name,
    is_compound_type,
    normalize_name,
)


@pytest.fixture(scope="function")
def parser():
    """Test fixture that provides an empty parser."""
    return ArgumentParser(prog="parser_for_tests")


@pytest.mark.parametrize(
    "input_command,expected_output",
    [
        ("no parsing here", "no parsing here"),
        ("partial_parsing-required", "partial-parsing-required"),
        ("a_lot_of_parsing-required", "a-lot-of-parsing-required"),
    ],
)
def test_name_normalization(input_command: str, expected_output: str):
    """Tests if command normalization works."""
    assert normalize_name(input_command) == expected_output


@pytest.mark.parametrize(
    "help_str,type,default,output",
    [
        (
            "This is help text.",
            "int",
            "10",
            "This is help text.\nType: int (default: 10)",
        ),
        (
            "Something useful.",
            "float",
            None,
            "Something useful.\nType: float ",
        ),
        (
            "Meaningful description.",
            None,
            "20.f",
            "Meaningful description.\n(default: 20.f)",
        ),
        ("Short description", None, None, "Short description"),
    ],
)
def test_formatting_help(
    help_str: str, type: Optional[str], default: Optional[str], output: str
):
    """Tests if a help message is formatted properly."""
    assert (
        format_help(help_text=help_str, type=type, default=default) == output
    )


@pytest.mark.parametrize(
    "type_name,representation",
    [
        (Dict[str, str], "dict[str, str]"),
        (dict[str, float], "dict[str, float]"),
        (List[int], "list[int]"),
        (list[bool], "list[bool]"),
        (Callable, "Callable[]"),
    ],
)
def test_getting_type_name(type_name: Type, representation: str):
    """Tests if types are correctly converted to their names (in strings)."""
    assert get_type_name(type_name) == representation


class MyEnum(Enum):
    """Enum for testing `get_evaluation_function` with `Enum` type."""

    A = 1
    B = 2
    C = 3


@pytest.mark.parametrize(
    "input_type, expected",
    [(int, int), (float, float), (MyEnum, MyEnum), (str, str), (bool, bool)],
)
def test_getting_evaluation_function_for_primitive_types(input_type, expected):
    """Tests evaluation of the primitive types."""
    assert get_evaluation_function(input_type) == expected


@pytest.mark.parametrize(
    "input_type, input_value, expected",
    [
        (Dict[str, int], '\'{"a": 1, "b": 2}\'', {"a": 1, "b": 2}),
        (List[int], "1 2 3", [1, 2, 3]),
        (List[str], "foo bar baz", ["foo", "bar", "baz"]),
        (int, "42", 42),
        (NoneType, "None", None),
    ],
)
def test_getting_evaluation_function_for_complex_types(
    input_type, input_value, expected
):
    """Tests evaluation of the complex data types."""
    parser = ArgumentParser()
    parser.add_argument(
        "arg",
        type=get_evaluation_function(input_type),
        nargs="+" if get_origin(input_type) is list else None,
    )
    assert vars(parser.parse_args(shlex.split(input_value)))["arg"] == expected


@pytest.mark.parametrize(
    "to_check, is_compound",
    [
        (Union[str, float], True),
        (List[int], True),
        (Dict[str, str], True),
        (dict[str, dict[str, str]], True),
        (float, False),
        (int, False),
        (bool, False),
    ],
)
def test_checking_if_type_is_compound(to_check: Type, is_compound: bool):
    """Tests `is_compound_type` checking if a given type is compound."""
    assert is_compound_type(to_check) == is_compound


def test_adding_positional_argument(parser):
    """Tests adding a positional argument to the parser."""
    parameter = Parameter.POSITIONAL_OR_KEYWORD
    type_hint = {"ip": str}
    add_parse_argument(parser, parameter, "ip", type_hint)

    # The first action is the `help`, second - `ip` argument
    expected_parser_arg_count = 2
    assert len(parser._actions) == expected_parser_arg_count

    added_action = parser._actions[1]
    t = added_action.type
    assert t is str
