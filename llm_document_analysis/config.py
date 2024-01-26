# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module containing tools for class configuration."""

import dataclasses
import inspect
import io
import os
import pprint
import typing
from abc import ABC
from collections import defaultdict
from enum import Enum
from itertools import chain, takewhile
from pathlib import Path
from typing import Annotated, Any, Iterable, Optional, get_args, get_origin

from llm_document_analysis.utils.resource_manager import URI

CONFIG_TEMPLATE = """\
{% for configurable in configurables %}\
[{{ configurable[0]|join('.') }}]
{% for param in configurable[1] %}\
{{ param[0] }} = {{ param[1] }}
{% endfor %}
{% endfor %}\
"""


class ConfigException(Exception):
    """Configuration related exception."""

    ...


class Converter(ABC):
    """Handles conversion of parameters."""

    supported_targets: "list[type]" = []
    _converters: "list[Converter]" = []

    def __init_subclass__(cls) -> None:
        """Registers converters."""
        super().__init_subclass__()
        cls._converters.append(cls)

    @classmethod
    def decode(cls, target: type, param: str):
        return param

    @classmethod
    def encode(cls, param: Any):
        return str(param)

    @staticmethod
    def _encode_with_quotes(param: Any):
        return '"' + str(param) + '"'

    @classmethod
    def supports(cls, target: type) -> bool:
        for t in cls.supported_targets:
            try:
                matches = issubclass(target, t)
            except TypeError:
                matches = target == t

            if matches:
                return True

        return False

    @classmethod
    def dispatch(cls, target: type) -> "Optional[Converter]":
        for converter in cls._converters:
            if converter.supports(target):
                return converter


class EnumConverter(Converter):
    """Converts enums."""

    supported_targets = [Enum]

    @staticmethod
    def _encode_values(target: type[Enum]):
        return "{" + ", ".join([i.value for i in target]) + "}"

    @classmethod
    def _panic_if_not_member(cls, target: type[Enum], param: str):
        values = [i.value for i in target]
        if param in values:
            return

        raise ValueError(
            f"Wrong enum value {param} for {target.__name__}. "
            f"Available: {cls._encode_values(target)}"
        )

    @classmethod
    def decode(cls, target: type[Enum], param: str):
        cls._panic_if_not_member(target, param)
        return target(param)

    @classmethod
    def encode(cls, param: Enum):
        values = cls._encode_values(type(param))
        return f"{cls._encode_with_quotes(param.value)} # {values}"


class EnumValueConverter(EnumConverter):
    """Converts enums to values."""

    @classmethod
    def decode(cls, target: type[Enum], param: str):
        cls._panic_if_not_member(target, param)
        return param


class StrConverter(Converter):
    """Converts strings."""

    supported_targets = [str]

    @classmethod
    def encode(cls, param: str):
        return cls._encode_with_quotes(param)


class BoolConverter(Converter):
    """Converts booleans."""

    supported_targets = [bool]

    @classmethod
    def encode(cls, param: bool):
        return "true" if param else "false"


class NumberConverter(Converter):
    """Converts numbers."""

    supported_targets = [int, float]

    @classmethod
    def decode(cls, target: type, param: str):
        return target(param)


class PathConverter(Converter):
    """Converts Path."""

    supported_targets = [os.PathLike[str], os.PathLike, URI]

    @classmethod
    def decode(cls, target: type, param: str):
        return Path(param)

    @classmethod
    def encode(cls, param: str):
        return cls._encode_with_quotes(param)


class OptionalConverter(Converter):
    """Unwraps Optional and performs conversion."""

    supported_targets = [typing.Optional]

    @classmethod
    def supports(cls, target: type) -> bool:
        if typing.get_origin(target) != typing.Union:
            return False

        return type(None) in typing.get_args(target)

    @classmethod
    def decode(cls, target: type, param: str):
        if not (args := typing.get_args(target)):
            return args

        unwrapped_target = [t for t in args if t != type(None)][0]
        if unwrapped__converter := cls.dispatch(unwrapped_target):
            return unwrapped__converter.decode(unwrapped_target, param)

        raise ValueError(
            f"Converter for '{unwrapped_target.__name__}' is missing."
        )

    @classmethod
    def encode(cls, param: Any):
        if unwrapped__converter := cls.dispatch(type(param)):
            return unwrapped__converter.encode(param)

        raise ValueError(f"Converter for '{type(param).__name__}' is missing.")


@dataclasses.dataclass
class Parameter:
    """Configuration parameter description."""

    name: str
    help: Optional[str]
    arg_type: Optional[type] = None
    default: Optional[Any] = None
    recommended: Optional[Any] = None
    converter: Converter = None


@dataclasses.dataclass
class Recommended:
    """Wrapper for a recommended value."""

    value: Any


class Configurable:
    """
    Makes inheriting classes configurable.

    By default, direct inheritors are path roots.
    """

    _elements = {}
    _children = defaultdict(list)

    def __init_subclass__(cls) -> None:
        """
        Registers a new configurable class.
        """
        super().__init_subclass__()

        cls.__check_path_exists()
        cls.__expand_children()

        path = cls.config_path()
        cls._elements[path] = cls

    @classmethod
    def __expand_children(cls):
        path = cls.config_path()
        new_children = [path[-1]]
        new_grandchildren = [*cls.config_param_names()]

        if err := set(cls._children[path[:-1]]).intersection(new_children):
            err_str = ", ".join(err)
            msg = (
                f"{cls.__name__} ({path[-1]}) overlaps the parameters "
                f"of its parent: {err_str}"
            )
            raise ConfigException(msg)

        if err := set(cls._children[path]).intersection(new_grandchildren):
            err_str = ", ".join(err)
            msg = f"{cls.__name__} parameters overlap its children: {err_str}"
            raise ConfigException(msg)

        cls._children[path[:-1]].extend(new_children)
        cls._children[path].extend(new_grandchildren)

    @classmethod
    def __check_path_exists(cls):
        path = cls.config_path()
        if (other := cls._elements.get(path)) and other != cls:
            msg = (
                f"'{cls.__name__}' and '{other.__name__}' have the "
                f"same path: '{'.'.join(path)}'"
            )
            raise ConfigException(msg)

    @classmethod
    def supported(cls) -> Iterable["type[Configurable]"]:
        return cls._elements.values()

    @classmethod
    def config_children(cls) -> Iterable["type[Configurable]"]:
        subclasses = cls.__subclasses__()
        for subclass in subclasses[:]:
            subclasses.extend(subclass.config_children())
        return set(subclasses)

    @classmethod
    def _validate_param_not_config(cls, param: Parameter) -> bool:
        return param.arg_type is not Config

    @classmethod
    def _validate_param(cls, param: Parameter) -> bool:
        return cls._validate_param_not_config(param)

    @classmethod
    def _config_params(cls) -> Iterable[Parameter]:
        return cls._config_params_from_func(cls, cls.__init__)

    @classmethod
    def config_params(cls) -> Iterable[Parameter]:
        return list(filter(cls._validate_param, cls._config_params()))

    @classmethod
    def config_param_names(cls) -> Iterable[str]:
        return [param.name for param in cls.config_params()]

    @classmethod
    def _config_params_from_func(
        cls, func, doc_func=None
    ) -> "Iterable[Parameter]":
        import docstring_parser

        if doc_func is None:
            doc_func = func

        params = []
        docstring = docstring_parser.parse(inspect.getdoc(doc_func))
        param_help_map = {
            param.arg_name: param.description for param in docstring.params
        }

        for param in inspect.signature(func).parameters.values():
            arg_name = param.name
            arg_default = (
                param.default if param.default is not param.empty else None
            )

            arg_type = (
                param.annotation
                if param.annotation is not param.empty
                else None
            )

            recommended = None
            if get_origin(arg_type) is Annotated:
                args = get_args(arg_type)
                arg_type = args[0]
                if isinstance(rec := args[-1], Recommended):
                    recommended = rec.value

            arg_help = param_help_map.get(param.name)
            converter = (
                None if arg_type is None else Converter.dispatch(arg_type)
            )
            params.append(
                Parameter(
                    name=arg_name,
                    arg_type=arg_type,
                    converter=converter,
                    default=arg_default,
                    recommended=recommended,
                    help=arg_help,
                )
            )
        return params

    @classmethod
    def config_path(cls) -> tuple[str, ...]:
        path = [c for c in cls.mro() if issubclass(c, Configurable)]
        cut = takewhile(lambda x: x != Configurable, path)
        return tuple([p.config_name() for p in reversed(list(cut))])

    @classmethod
    def config_name(cls) -> str:
        return cls.__name__.lower()

    @classmethod
    def config_action(cls, **kwargs) -> None:
        ...


class Config:
    """Allows for loading configurations in various formats."""

    def __init__(
        self, entries: dict[type[Configurable], dict], convert: bool = True
    ) -> None:
        self._entries = self._convert_entries(entries) if convert else entries
        self._execute_actions()

    def __str__(self) -> str:
        """A human readable config representation."""
        return pprint.pformat(
            {
                f"{k.__module__}.{k.__qualname__}": v
                for k, v in self._entries.items()
            }
        )

    def _convert_entries(
        self, entries: dict[type[Configurable], dict]
    ) -> dict[type[Configurable], dict]:
        converted_entries = {}
        for c_type, entry in entries.items():
            params = {p.name: p for p in c_type.config_params()}
            new_entry = {}
            for k, v in entry.items():
                param = params[k]
                if conv := param.converter:
                    v = conv.decode(param.arg_type, v)

                new_entry[k] = v

            converted_entries[c_type] = new_entry
        return converted_entries

    @classmethod
    def _build(
        cls, config_dict: dict[str, dict], skip_non_existing: bool = False
    ) -> dict:
        results = {}
        queue: list[tuple[dict, str]] = []

        for k, v in config_dict.items():
            queue.append((v, (k,)))

        while queue:
            cur, pos = queue.pop()

            if pos not in Configurable._elements and skip_non_existing:
                continue

            ccls = cls._cls_at_pos(pos)
            params = ccls.config_param_names()
            results[ccls] = {}
            for k, v in cur.items():
                if not skip_non_existing:
                    cls._validate_child(pos, k)

                if k in params:
                    results[ccls][k] = v
                    continue

                new_pos = (*pos, k)
                if new_pos in Configurable._elements or skip_non_existing:
                    queue.append((v, new_pos))
                    continue

                msg = (
                    "Configurable's internal state is broken. "
                    "This should never happen.\n"
                    f"{pprint.pformat(Configurable._children)}\n"
                    f"{pprint.pformat(Configurable._elements)}\n"
                )
                raise ConfigException(msg)

        return results

    def _execute_actions(self):
        for cls, params in self._entries.items():
            cls.config_action(**params)

    @classmethod
    def _cls_at_pos(cls, pos) -> type[Configurable]:
        if pos not in Configurable._elements:
            element_names = "\n".join(
                [".".join(el) for el in Configurable._elements]
            )
            msg = (
                f"'{'.'.join(pos)}' doesn't match any class path.\n"
                f"\nThe existing paths are:\n{element_names}"
            )
            raise ConfigException(msg)

        return Configurable._elements[pos]

    @classmethod
    def _validate_child(cls, pos, k):
        if k not in Configurable._children[pos]:
            pos_str = ".".join(pos)
            msg = f"'{k}' is not a valid child for '{pos_str}'"
            raise ConfigException(msg)

    @classmethod
    def _ensure_file(cls, fp) -> io.BufferedReader:
        if isinstance(fp, str) or isinstance(fp, os.PathLike):
            fp = open(fp, "rb")

        if not isinstance(fp, io.BufferedReader):
            msg = "Invalid file"
            raise ValueError(msg)

        return fp

    def remove(self, entry: type[Configurable]):
        if entry in self._entries:
            del self._entries[entry]

    def get(self, cls) -> dict[str, Any]:
        return self._entries.get(cls, {})

    def merge(self, other: "Config") -> "Config":
        entries = defaultdict(dict)
        for configurable, params in chain(
            self._entries.items(), other._entries.items()
        ):
            entries[configurable] |= params

        return self.__class__(dict(entries))

    @classmethod
    def get_positions(
        cls, classes: Iterable[type[Configurable]]
    ) -> Iterable[tuple[str, ...]]:
        results = set()
        for target in classes:
            for pos, ccls in Configurable._elements.items():
                if issubclass(ccls, target):
                    results.add(pos)

        return results

    @classmethod
    def from_dict(cls, dict, skip_non_existing: bool = False) -> "Config":
        return cls(cls._build(dict, skip_non_existing=skip_non_existing))

    @classmethod
    def from_list(
        cls,
        elements: dict[tuple[str, ...], dict],
        skip_non_existing: bool = False,
    ) -> "Config":
        entries = {}
        for pos, params in elements.items():
            if pos not in Configurable._elements and skip_non_existing:
                continue
            ccls = cls._cls_at_pos(pos)
            if not set(params.keys()).issubset(ccls.config_param_names()):
                raise ConfigException("Invalid params")

            entries[ccls] = params

        return Config(entries)

    @classmethod
    def from_toml(cls, fp, skip_non_existing: bool = False) -> "Config":
        import tomllib

        fp = cls._ensure_file(fp)
        return cls.from_dict(tomllib.load(fp), skip_non_existing)

    @classmethod
    def from_toml_str(
        cls, conf: str, skip_non_existing: bool = False
    ) -> "Config":
        import tomllib

        return cls.from_dict(tomllib.loads(conf), skip_non_existing)

    @classmethod
    def from_json(cls, fp, skip_non_existing: bool = False) -> "Config":
        import json

        fp = cls._ensure_file(fp)
        return cls.from_dict(json.load(fp), skip_non_existing)

    @classmethod
    def from_json_str(
        cls, conf: str, skip_non_existing: bool = False
    ) -> "Config":
        import json

        return cls.from_dict(json.loads(conf), skip_non_existing)

    @classmethod
    def from_recommended(cls) -> "Config":
        entries = {}
        for element in Configurable.supported():
            entries[element] = {
                param.name: param.recommended or param.default
                for param in element.config_params()
                if (param.recommended or param.default) is not None
            }
        return Config(entries, convert=False)

    def generate_toml(self) -> str:
        configurables = []
        for entry in self._entries:
            params = []
            for param in entry.config_params():
                value = self.get(entry).get(
                    param.name, param.recommended or param.default
                )
                converter = param.converter
                if value and param.converter:
                    params.append((param.name, converter.encode(value)))

            if params:
                configurables.append((entry.config_path(), params))
        configurables = sorted(configurables)

        from jinja2 import Template

        return Template(CONFIG_TEMPLATE).render(configurables=configurables)
