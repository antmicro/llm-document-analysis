"""
Module for parsing commands in interactive mode.
"""


import typing
from argparse import (
    ArgumentError,
    ArgumentParser,
    BooleanOptionalAction,
    RawTextHelpFormatter,
)
from ast import literal_eval
from enum import Enum
from inspect import Parameter, signature
from io import StringIO
from pathlib import Path
from typing import Callable, Dict, List, Optional, Type, Union

from docstring_parser import parse


class SilentArgumentParser(ArgumentParser):
    """
    Class for changing the error.

    It is done to prevent a process termination via `sys.exit` and printing
    the error message to stderr in case `ArgumentParser.parse_args` fails to
    parse a string.
    """

    def error(self, message):
        raise ArgumentError(None, message)

    def exit(self, status=0, message=None):
        raise message


def normalize_name(name: str) -> str:
    """
    Normalizes name of the command argument.

    Parameters
    ----------
    name : str
        Name to normalize

    Returns
    -------
    str
        Normalized name
    """
    return name.replace("_", "-")


def format_help(
    help_text: str,
    type: Optional[str] = None,
    default: Optional[str] = None,
) -> str:
    """
    Formats help message of an argument.

    Parameters
    ----------
    help_text : str
        Help message
    type : Optional[str]
        Type of the argument
    default : Optional[str]
        Default value of the argument

    Returns
    -------
    str
        Formatted text
    """
    formatted = ""

    if type is not None:
        formatted += f"Type: {type} "
    if default is not None:
        formatted += f"(default: {default})"
    if formatted:
        help_text += f"\n{formatted}"

    return help_text


def get_type_name(tp: Type) -> str:
    """
    Retrieves the name of the type.

    Supports type hints from `typing`.

    Parameters
    ----------
    tp : Type
        Type to be processed

    Returns
    -------
    str
        Name of the type
    """
    if hasattr(tp, "__origin__"):
        origin = typing.get_origin(tp).__name__
        args = ", ".join(get_type_name(arg) for arg in typing.get_args(tp))
        return f"{origin}[{args}]"
    else:
        return tp.__name__


def is_optional(to_check: Type) -> bool:
    """
    Checks whether parameter is Optional.

    It is preferred over `<type> is Optional`, because it also gives
    `True` when Optional contains some type.

    Parameters
    ----------
    to_check : Type
        Type to check

    Returns
    -------
    bool
        Returns true if type is Optional. Otherwise - False.
    """
    if typing.get_origin(to_check) is Union:
        args = typing.get_args(to_check)
        return type(None) in args and len(args) == 2
    return False


def unwrap_parse_type_if_optional(to_unwrap: Type) -> Type:
    """
    It takes the type, and if it is `Optional[...]`, then it returns the
    inner type. Otherwise, it returns the type passed into the function.

    Parameters
    ----------
    to_unwrap : Type
        Type of a parameter

    Returns
    -------
    Type
        Type that is inside of type `Optional`
    """
    if is_optional(to_unwrap):
        return next(
            t for t in typing.get_args(to_unwrap) if t is not type(None)
        )
    return to_unwrap


def is_compound_type(to_check: Type) -> bool:
    """
    Checks whether given type contains any other type within itself,
    e.g. `Union[str, floag]`, `List[int]`, `Dict[str, int]`.

    Parameters
    ----------
    to_check : Type
        Type to check

    Returns
    -------
    bool
        True if contains, otherwise - False
    """
    return bool(typing.get_args(to_check))


def get_evaluation_function(to_evaluate: Type) -> Union[Type, Callable]:
    """
    Creates evaluation function of the type. The function also considers
    inner types recursively.

    A list of cases:
    - Optional should be unwrapped before the call of this function.
    - A List is split by ','.
    - A Dict is evaluated by the Python, annotations of inner types are ignored
    - A special case `List[Path]` consumes a single
      string and expands it according to the filesystem.
    - Supports enums

    Parameters
    ----------
    to_evaluate : Type
        Type to evaluate

    Returns
    -------
    Union[Type, Callable]
        If the type is standard, the parameter, passed into a function, is
        returned - it will invoke type cast if applied. Otherwise - creates
        the evaluation function manually and returns `Callable`

    """
    if to_evaluate in (int, float, bool, Path):
        return to_evaluate

    if to_evaluate is type(None):
        return lambda s: None if s.strip() == "None" else None

    try:
        if issubclass(to_evaluate, Enum):
            return to_evaluate
    except TypeError:
        pass

    if not (
        isinstance(to_evaluate, typing._GenericAlias)
        or isinstance(to_evaluate, typing._SpecialGenericAlias)
    ):
        return str

    origin = typing.get_origin(to_evaluate)

    if origin is dict:
        return lambda s: literal_eval(s)

    if origin is list:
        if is_compound_type(to_evaluate):
            inner_type = next(
                t for t in typing.get_args(to_evaluate) if t is not type(None)
            )
            return get_evaluation_function(inner_type)

    return str


def add_parse_argument(
    parser: ArgumentParser,
    parameter: Parameter,
    docstring_description: str,
    function_type_hints: Dict[str, Type],
) -> None:
    """
    Adds a parameter to a parser.

    Parameters
    ----------
    parser : ArgumentParser
        Parser, to which the parameter is added
    parameter : Parameter
        Parameter to be added
    docstring_description : str
        Description of the argument
    function_type_hints : Dict[str, Type]
        Mapping from the name of a parameter in function to a type.
        Usually generated by `typing.get_type_hints`

    Raises
    ------
    ValueError:
        Raised when Optional parameter does not have default value
        and when Union is passed
    """
    new_parameter_name = normalize_name(parameter.name)
    parameter_type = function_type_hints.get(parameter.name, str)
    optional = is_optional(parameter_type)

    if optional and parameter.default is Parameter.empty:
        msg = "Optional type does not have default value"
        raise ValueError(msg)

    parameter_type = unwrap_parse_type_if_optional(parameter_type)
    evaluation_function = get_evaluation_function(parameter_type)
    parameter_type_name = get_type_name(parameter_type)

    if parameter_type is bool:
        bool_default = (
            f"--{new_parameter_name}"
            if parameter.default
            else f"--no-{new_parameter_name}"
        )
        bool_descr = format_help(docstring_description, default=bool_default)
        parser.add_argument(
            f"--{new_parameter_name}",
            action=BooleanOptionalAction,
            help=bool_descr,
            default=parameter.default,
        )
        return

    choices = None
    nargs = None
    # typing annotations are not classes
    try:
        if issubclass(parameter_type, Enum):
            choices = list(parameter_type)
    except TypeError:
        pass

    if typing.get_origin(parameter_type) is list:
        nargs = "+"

    if not optional:
        parser.add_argument(
            new_parameter_name,
            type=evaluation_function,
            help=format_help(docstring_description, parameter_type_name),
            choices=choices,
            nargs=nargs,
        )
    else:
        parser.add_argument(
            f"--{new_parameter_name}",
            type=evaluation_function,
            default=parameter.default,
            required=False,
            help=format_help(
                docstring_description, parameter_type_name, parameter.default
            ),
            choices=choices,
            nargs=nargs,
        )


def setup_parser_from_function(
    name: str, function: Callable, description: str = ""
) -> ArgumentParser:
    """
    Checks the arguments of the function/class method and returns
    a parser for it.

    There are several considerations:
    - Optional parameters have to have a default value = None.
    - Type `bool` is treated as Optional, and set by a flag --<variable-name>.

    Parameters
    ----------
    name : str
        Name of the command
    function : Callable
        Function to be parsed
    description : str
        Description for a function

    Returns
    -------
    ArgumentParser
        Parser of the function arguments
    """
    parser = SilentArgumentParser(
        prog=name,
        add_help=False,
        description=description,
        formatter_class=RawTextHelpFormatter,
    )

    # Help message starts from capital letter
    msg = "Show this help message and exit"
    parser.add_argument("-h", "--help", action="help", help=msg)

    docstring_descriptions = {
        param.arg_name: param.description
        for param in parse(function.__doc__).params
    }
    function_signature = signature(function)
    type_hints = typing.get_type_hints(function)
    for parameter in function_signature.parameters.values():
        if parameter.name == "self":
            continue
        description = docstring_descriptions[parameter.name]
        add_parse_argument(parser, parameter, description, type_hints)

    return parser


def parse_arguments_decorator(
    name: str, method: Callable, description: str = ""
) -> Callable:
    """
    Decorator for a method. Parses arguments of the source
    method from the list of strings.

    Parameters
    ----------
    name : str
        Name of the command
    method : Callable
        Method to be decorated
    description : str
        Description of the method

    Returns
    -------
    Callable
        Decorated method
    """

    def inner(self, args: List[str]):
        parser = setup_parser_from_function(name, method, description)

        # Retrieve str if help flag is set
        if "-h" in args or "--help" in args:
            help_message = StringIO()
            parser.print_help(file=help_message)
            return help_message.getvalue()

        args = parser.parse_args(args)
        args_dict = vars(args)
        return method(**args_dict)

    return inner
