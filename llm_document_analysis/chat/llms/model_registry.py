# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing mechanisms for mapping model name and class responsible for
its handling.
"""

from typing import Dict, Iterator, Type

from llm_document_analysis.chat.llms.base import ChatModel
from llm_document_analysis.config import Config, Configurable
from llm_document_analysis.utils.logger import Logger

# Dictionary mapping model name with a corresponding class
_NAME_TO_MODEL: Dict[str, Type[ChatModel]] = {}


def register_model(name: str, override: bool = False) -> Type[ChatModel]:
    """
    Decorator registering class as a model.

    Parameters
    ----------
    name : str
        Name of the model
    override : bool
        Whether existing name should be overridden

    Returns
    -------
    Type[ChatModel]
        Class of the model
    """

    def decorator(cls):
        assert issubclass(cls, ChatModel), "Decorated class is not a model"
        if name in _NAME_TO_MODEL and not override:
            raise ModelNameExists(f"{name} model already exists")
        _NAME_TO_MODEL[name] = cls
        return cls

    return decorator


def get_model(name: str) -> Type[ChatModel]:
    """
    Returns class associated with name.

    Parameters
    ----------
    name : str
        Name of the model

    Returns
    -------
    Type[ChatModel]
        Class of the model

    Raises
    ------
    ModelNotFound
        Raised when there is no model registered with given name
    """
    cls = _NAME_TO_MODEL.get(name, None)
    if cls is None:
        raise ModelNotFound(f"Model {name} does not exist")
    return cls


def init_model_from_config(name: str, config: Config) -> ChatModel:
    """
    Creates an instance of a model from the config.

    Parameters
    ----------
    name : str
        Name of the model.
    config : Config
        Configuration.

    Returns
    -------
    ChatModel
        Instance of the model.

    Raises
    ------
    ValueError:
        Raised when the required parameters are missing from config.
    """
    llm_model = get_model(name)

    model_config = {}

    parent = llm_model.__mro__[1]
    if issubclass(parent, Configurable):
        model_config = config.get(parent)

    model_config |= config.get(llm_model)

    if name.startswith("openai"):
        return llm_model(**{k: v for k, v in model_config.items()})

    if not model_config.get("model_path"):
        raise ValueError(f"'model_path' for '{name}' is missing.")

    llm = llm_model(
        model_config["model_path"],
        model_config={
            k: v for k, v in model_config.items() if k != "model_path"
        },
        disable_logging=Logger.should_disable_third_party_logging(),
    )

    return llm


def get_model_names() -> Iterator[str]:
    """
    Returns all model names available in registry.

    Returns
    -------
    Iterator[str]
        Iterable object contacting all names available in registry.
    """
    return _NAME_TO_MODEL.keys()


class ModelNameExists(Exception):
    """
    Exception raised when new model is trying to override existing one.
    """

    ...


class ModelNotFound(Exception):
    """
    Exception raised when model with given name is not registered.
    """

    ...
