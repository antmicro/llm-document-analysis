# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing the base class for image pipeline stages.
"""

from typing import Self

from llm_document_analysis.config import Config, Configurable


class ImagePipelineStage(Configurable):
    """Groups the configuration of all image pipeline stages."""

    @classmethod
    def config_name(cls) -> str:
        if cls.__name__ == "ImagePipelineStage":
            return "image"
        return cls.__name__.lower()

    @classmethod
    def from_name(cls, name: str, config: Config | None = None) -> Self:
        """
        Creates a stage implementation by its name.

        Parameters
        ----------
        name : str
            Name of the stage implementation
        config : Config | None
            Configuration with parameters of the stage

        Returns
        -------
        Self
            Created stage, an instance of the class it was called on

        Raises
        ------
        ValueError
            Raised when there is no implementation with the given name
        """
        stages = {
            c.config_name(): c
            for c in cls.config_children()
            if issubclass(c, cls)
        }
        if name.lower() not in stages:
            msg = (
                f"Unknown {cls.config_name()} '{name}', "
                f"available: {', '.join(sorted(stages))}"
            )
            raise ValueError(msg)
        stage_cls = stages[name.lower()]
        return stage_cls(**(config.get(stage_cls) if config else {}))
