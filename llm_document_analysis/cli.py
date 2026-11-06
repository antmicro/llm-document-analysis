# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Tools for building CLIs.
"""

import functools
import inspect
import os
import sys
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Callable, get_args, get_origin

import typer

from llm_document_analysis.config import Config, Configurable, Parameter
from llm_document_analysis.utils.logger import Logger

LOCAL_ID = "local"


class ConfigurableCLI(Configurable):
    """Base class for configurable CLI commands."""

    @classmethod
    def config_name(cls) -> str:
        return "cli"

    @classmethod
    def _validate_param(cls, param: Parameter) -> str:
        return (
            cls._validate_param_not_config(param)
            and get_origin(param.arg_type) is not list
            and all(
                get_origin(arg) is not list for arg in get_args(param.arg_type)
            )
        )


class CLICommand:
    """Registers commands with support for config overrides."""

    _DEST_MARKER = "__DEST__"
    _CONFIG_PARAM = "config"
    _registered_commands = defaultdict(list)

    def __init__(
        self,
        configurables: Iterable[type[Configurable]] = None,
        configurable: bool = False,
        cli_configurables: bool = False,
        use_recommended: bool = False,
    ):
        """
        Registers commands with support for config overrides.

        Parameters
        ----------
        configurables : Iterable[type[Configurable]]
            Iterable over types that inherit from `Configurable`. If none is
            passed, `Config` is not created and redirected into the annotated
            function
        configurable : bool
            Whether the command can be configured from the configuration file
        cli_configurables : bool
            Whether to get configuration of CLI commands
        use_recommended : bool
            Whether to get recommended configuration and default configuration
            explicitly
        """
        self.configurables = configurables if configurables else []
        self.configurable = configurable
        self._dest_map = {}
        self._func = None

        self.configurable = configurable
        self.configurable_cls = None
        self.cli_configurables = cli_configurables
        self.use_recommended = use_recommended
        self.loaded_config = None

    @classmethod
    def _create_configurable_cls(cls, f: Callable):
        class ParameterConfig(ConfigurableCLI):
            @classmethod
            def config_name(cls) -> str:
                return f.__name__.lower()

            @classmethod
            def _config_params(cls) -> Iterable[str]:
                return cls._config_params_from_func(f)

        return ParameterConfig

    def __call__(self, f):
        self._func = f
        self._registered_commands[f.__module__].append(self)

        if self.configurable:
            self.configurable_cls = self._create_configurable_cls(f)

        def wrapper(*args, **kwargs):
            return self._func(*args, **kwargs)

        return functools.update_wrapper(wrapper, f)

    def _config_from_kwargs(self, **kwargs):
        _ = self.get_command()

        entries = defaultdict(dict)
        for k, v in kwargs.items():
            if not k.startswith(self._DEST_MARKER):
                continue

            path, param, default, recommended = self._dest_map[k]

            if v is not None:
                entries[path][param] = v
            elif self.use_recommended:
                if recommended is not None:
                    entries[path][param] = recommended
                elif default is not None:
                    entries[path][param] = default

        try:
            return Config.from_list(entries)
        except ValueError as error:
            raise typer.BadParameter(message=str(error))

    def _get_callback(self):
        def wrapper(*args, **kwargs):
            if self.configurables or self.configurable:
                config = self._config_from_kwargs(**kwargs)

                if file_conf := kwargs.get(self._CONFIG_PARAM):
                    config = file_conf.merge(config)

                if self.configurable:
                    kwargs = config.get(self.configurable_cls) | {
                        k: v for k, v in kwargs.items() if v is not None
                    }

                if not self.cli_configurables:
                    for entry in ConfigurableCLI.config_children():
                        config.remove(entry)

                kwargs[self._CONFIG_PARAM] = config
                kwargs = {
                    k: v
                    for k, v in kwargs.items()
                    if not k.startswith(self._DEST_MARKER)
                }

            return self._func(*args, **kwargs)

        return functools.update_wrapper(wrapper, self._func)

    @property
    def name(self) -> str:
        return self._func.__name__

    def _params_from_configurables(self):
        new_params = []
        added_configurables = set()
        all_configurables = []
        for configurable in self.configurables:
            children = configurable.config_children()
            candidates = [configurable, *children]
            for candidate in candidates:
                if candidate not in added_configurables:
                    all_configurables.append(candidate)
                    added_configurables.add(candidate)

        for configurable in all_configurables:
            path = configurable.config_path()
            for param in configurable.config_params():
                pos = (*path, param.name)
                cli_pos = (*path, param.name)
                cli_name = f"--{'-'.join(cli_pos)}".replace("_", "-")
                dest_name = f"{self._DEST_MARKER}{abs(hash(pos))}"

                panel = ".".join(path)
                new_params.append(
                    typer.core.TyperOption(
                        param_decls=[cli_name, dest_name],
                        help=param.help,
                        rich_help_panel=panel,
                    )
                )
                self._dest_map[dest_name] = (
                    path,
                    param.name,
                    param.default,
                    param.recommended,
                )

        return sorted(new_params, key=lambda x: x.rich_help_panel)

    def _add_help_to_params(
        self,
        params: Iterable[typer.core.TyperOption],
        param_help_map: dict[str, str],
    ):
        for param in params:
            if not param.help:
                param.help = param_help_map.get(param.name)

    @functools.cache
    def get_command(self):
        import docstring_parser

        docstring = docstring_parser.parse(inspect.getdoc(self._func))

        cmd_info = typer.models.CommandInfo(
            self.name,
            callback=self._get_callback(),
            help=docstring.description,
        )
        cmd = typer.main.get_command_from_info(
            cmd_info, pretty_exceptions_short=True, rich_markup_mode=True
        )

        new_params = [
            *cmd.params,
            *self._params_from_configurables(),
        ]

        param_help_map = {
            param.arg_name: param.description for param in docstring.params
        }
        self._add_help_to_params(new_params, param_help_map)

        cmd.params = new_params
        return cmd


def load_config(
    skip_non_existing: bool = False
) -> Callable[[os.PathLike | str], Config]:
    """Load config safely."""

    def _wrapper(path: os.PathLike | str) -> Config:
        path = Path(path)
        if not path.is_file():
            Logger.info(f"'{path}' not found.")
            return Config({})

        try:
            return Config.from_toml(path, skip_non_existing=skip_non_existing)
        except ValueError as error:
            raise typer.BadParameter(message=str(error))

    return _wrapper


config_option = typer.Option(parser=load_config())
config_option_skip_non_existing = typer.Option(
    parser=load_config(skip_non_existing=True)
)
skipped_option = typer.Option(
    parser=lambda _: _, hidden=True, expose_value=False
)


def _app(get_command: Callable):
    def app():
        """Run application."""
        sys.excepthook = typer.main.except_hook
        try:
            get_command()()
        except Exception as e:
            setattr(
                e,
                typer.main._typer_developer_exception_attr_name,
                typer.models.DeveloperExceptionConfig(
                    pretty_exceptions_enable=True,
                    pretty_exceptions_show_locals=True,
                    pretty_exceptions_short=False,
                ),
            )
            raise e

    return app


def create_app(module_name: str) -> Callable:
    """Create group from a single command.

    Parameters
    ----------
    module_name : str
        Name of the module

    Returns
    -------
    Callable
        CLI app
    """
    command = CLICommand._registered_commands[module_name][0].get_command
    return _app(command)


def create_group_and_app(*module_names: str):
    """Creates group and app for specific modules."""

    def group():
        """Create Typer group from CLI commands."""
        return typer.core.TyperGroup(
            commands={
                cmd.name: cmd.get_command()
                for module_name in module_names
                for cmd in CLICommand._registered_commands[module_name]
            }
        )

    return group, _app(group)
