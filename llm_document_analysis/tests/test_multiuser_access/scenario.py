# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
The module defines flow of `Scenario` (a set of actions performed by `User`).
Scenarios are parametrized and may run in concurrently.
"""

import logging
import os
import random
import time
from dataclasses import dataclass
from enum import Enum
from importlib.abc import Traversable
from importlib.resources import files
from pathlib import Path
from typing import Iterator

from llm_document_analysis.retrieval.storage.entry import DocId
from llm_document_analysis.tests.test_multiuser_access.user import User
from llm_document_analysis.utils.dataset.loader import DatasetLoader
from llm_document_analysis.utils.dataset.strategies import (
    DatasetEntry,
    SourceRegex,
)
from llm_document_analysis.utils.filesystem import (
    create_text_file,
)


class ActionType(Enum):
    """Types of actions available to a user."""

    SEND_PROMPT = "send_prompt"
    ADD_DOCUMENT = "add_document"
    REMOVE_DOCUMENT = "remove_document"
    LOAD_DOCUMENT = "load_document"
    UNLOAD_DOCUMENT = "unload_document"
    LIST_DOCUMENTS = "list_documents"
    REFRESH_SESSION = "refresh_session"


@dataclass
class Action:
    """Class represents a parametrized action user may undertake."""

    type: ActionType
    probability: float = 1.0
    suggested_prompt: str | None = None
    delay_before_next_action: float = 0  # in seconds

    def __post_init__(self):
        """Verify if probability has a reasonable value."""
        if self.probability < 0.0 or self.probability > 1.0:
            raise ValueError(
                "Value of probability has to be in the range [0, 1] "
                f"but currently is equal to {self.probability}."
            )

    def __str__(self) -> str:
        """Provide handy printing of Action dataclass."""
        return (
            f"Action type: {self.type.value}, probability: {self.probability}"
        )


@dataclass
class DataSource:
    """Source of dataset to be used in Scenario class."""

    database_name: str
    yaml_config: Path | Traversable


class Scenario:
    """Scenario represents a user performing different actions."""

    def __init__(
        self,
        actions: list[Action],
        server_ip: str,
        server_port: int = 7777,
        timeout: int = 30,
        data_sources: list[DataSource] | None = None,
        randomize_questions_order: bool = False,
    ):
        """
        Initialiases fields, creates `User` connecting to a server,
        prepare a dataset loader.

        Parameters
        ----------
        actions : list[Action]
            List of action that will be performed. Order matters.
        server_ip : str
            IP address of a server.
        server_port : int, optional
            Port of a server, by default 7777
        timeout : int, optional
            Timeout in seconds. After that time, an exception will be raised.
            By default 30 seconds.
        data_sources : list[DataSource] | None, optional
            A list of sources to load.
        randomize_questions_order : bool, optional
            _description_, by default False

        Raises
        ------
        ValueError
            _description_
        """
        self._randomize_questions_order = randomize_questions_order
        self.timeout = timeout
        self._user = User(
            server_ip=server_ip, server_port=server_port, timeout=timeout
        )
        self.in_database: list[DocId] = []
        self.in_context: list[DocId] = []

        if actions == []:
            raise ValueError(
                "Empty list of actions. Provide at least one action "
                " to perform."
            )
        self.actions = actions
        self._init_dataset_loader(data_sources=data_sources)

    def _init_dataset_loader(
        self, data_sources: list[DataSource] | None = None
    ):
        self._dataset_loader = DatasetLoader()
        if data_sources is None:
            path_to_config = files(
                "llm_document_analysis.tests.test_multiuser_access"
            ).joinpath("test_dataset.yaml")

            data_sources = [
                DataSource(
                    database_name="parametrized_scenarios",
                    yaml_config=path_to_config,
                )
            ]

        for data_source in data_sources:
            self._dataset_loader.add_source(data_source.yaml_config)

        self._dataset_loader.current_dataset = data_sources[0].database_name
        self._data_sources = data_sources
        self._item_generator: Iterator[DatasetEntry] = self._get_item()

    def _get_item(self) -> Iterator[DatasetEntry]:
        item_generator = self._dataset_loader.parse(SourceRegex())
        items = list(item_generator)

        if self._randomize_questions_order:
            random.shuffle(items)

        yield from items

    def run(self) -> list:
        """Perform a set of actions provided in the constructor."""
        start_time = time.time()

        for action in self.actions:
            self._perform_action(action)
            if action.delay_before_next_action > 0:
                time.sleep(action.delay_before_next_action)

            if time.time() - start_time >= self.timeout:
                raise TimeoutError(
                    "Execution time has exceeded time for Scenario."
                )

        return self._get_responses()

    def _skip_action(self, action_probability: float) -> bool:
        return action_probability <= random.random()

    def _perform_action(self, action: Action):
        if self._skip_action(action.probability):
            logging.debug("Action %s was skipped.", action)
            return

        if not hasattr(self._user, action.type.value):
            raise KeyError(
                f"Method named `{action.type.value}` does not exist in User "
                "class."
            )

        match action.type.value:
            case "send_prompt":
                if action.suggested_prompt is None:
                    prompt = next(self._item_generator).question
                else:
                    prompt = action.suggested_prompt
                self._user.send_prompt(prompt=prompt)

            case "add_document":
                item = next(self._item_generator)
                paragraph = item.sources[0].entries[0]
                file_path = Path(os.path.basename(item.sources[0].path))
                content = paragraph.format()
                if not file_path.exists():
                    create_text_file(filename=file_path, content=content)

                doc_id = self._user.add_document(
                    file_path=str(file_path),
                    tag="",
                    file_type="raw",
                )
                self.in_database.append(doc_id)

            case "remove_document":
                doc_id = self.in_database.pop()
                self._user.remove_document(doc_id=doc_id)

            case "load_document":
                doc_id = self.in_database.pop()
                self.in_context.append(doc_id)
                self._user.load_document(doc_id=doc_id)

            case "unload_document":
                doc_id = self.in_context.pop()
                self.in_database.append(doc_id)
                self._user.unload_document(doc_id=doc_id)

            case "list_documents":
                self._user.list_documents()

            case "refresh_session":
                self._user.refresh_session()

            case _:
                raise KeyError(f"Unknown action type `{action.type.value}`.")

    def rerun(self) -> list:
        """
        Reruns the scenario by reusing the same session.
        """
        self._user.refresh_session()
        return self.run()

    def _get_responses(self) -> list:
        responses = self._user.get_responses()
        if responses is None:
            responses = []
        return responses
