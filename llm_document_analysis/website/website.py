# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Module enabling the website configuration with the TOML file."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from llm_document_analysis.config import (
    Config,
    Configurable,
    Parameter,
    PathConverter,
)


@dataclass
class Website(Configurable):
    """The class storing the website configuration data."""

    values = {
        "host": "0.0.0.0",
        "port": 7777,
        "https": False,
        "server_resources": Path("./server_resources"),
        "expose_local_documents": False,
    }

    def __init__(
        self,
        host: str = values["host"],
        port: int = values["port"],
        https: bool = values["https"],
        server_resources: Path = values["server_resources"],
        expose_local_documents: bool = values["expose_local_documents"],
    ):
        """
        Initialise values to configure the backend with them.
        """
        if host:
            Website.values["host"] = str(host)
        if port:
            Website.values["port"] = int(port)
        if isinstance(https, bool):
            Website.values["https"] = https
        elif isinstance(https, str):
            Website.values["https"] = (
                True if https.lower() == "true" else False,
            )
        if server_resources:
            Website.values["server_resources"] = Path(server_resources)
        if isinstance(expose_local_documents, bool):
            Website.values["expose_local_documents"] = expose_local_documents

    @classmethod
    def attach_web_config(cls, config: Config) -> Config:
        """
        Attach the default website configuration if not provided.

        Parameters
        ----------
        config : Config
            The current configuration instance.

        Returns
        -------
        Config
            The enriched configuration with website configuration.
        """
        Website(**config.get(Website))
        website_config = config.from_dict({"website": {**Website.values}})
        return config.merge(website_config)

    @classmethod
    def config_action(cls, **kwargs) -> None:
        """Action to perform when the configuration is loaded."""
        ...

    @classmethod
    def config_params(cls) -> Iterable[Parameter]:
        """Define the configuration parameters for this class."""
        return [
            Parameter(
                name="host",
                arg_type=str,
                default=cls.values["host"],
                help=(
                    "A network host address of the Web server, "
                    "such as an IP address."
                ),
            ),
            Parameter(
                name="port",
                arg_type=int,
                default=cls.values["port"],
                help="An network port to the Web server.",
            ),
            Parameter(
                name="https",
                arg_type=bool,
                default=cls.values["https"],
                help="Whether HTTPS is used - this secures cookies' values.",
            ),
            Parameter(
                name="server_resources",
                arg_type=Path,
                default=cls.values["server_resources"],
                help="Directory to store resources uploaded from clients.",
                converter=PathConverter,
            ),
            Parameter(
                name="expose_local_documents",
                arg_type=bool,
                default=cls.values["expose_local_documents"],
                help="Adds documents with local owner to web chat context.",
            ),
        ]
