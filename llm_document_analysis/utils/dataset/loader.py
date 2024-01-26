# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with DatasetLoader, which parser  YAML configuration files
that indicate, which Markdown documents to load.
"""

from pathlib import Path
from typing import Dict, Iterator, List

from llm_document_analysis.utils.dataset.strategies.base import (
    DatasetEntry,
    Strategy,
)


class DatasetLoader:
    """
    Loader of the datasets (question, answer, sources), uses YAML
    configuration files to load Markdown files.
    """

    def __init__(self, basepath: Path = Path(".")):
        """
        Set default path on top of which, sources will be added.
        Initialises variable.

        Variable `current_dataset` specifies which dataset
        should be used as YAML file may have multiple datasets.

        Parameters
        ----------
        basepath: Path
            Default path. Each source will be relative
            to this path.
        """
        self.current_dataset = ""
        self._basepath = basepath.resolve()
        self._sources = []
        self._configurations = []

    def add_source(self, paths: Path | List[Path]):
        """
        Add a source of YAML containing configuration.

        Parameters
        ----------
        paths : Path | List[Path]
            Path or list of paths containing YAML configuration.
        """
        if isinstance(paths, list):
            for path in paths:
                self._append_path(path)

        else:
            self._append_path(paths)

    def _append_path(self, path: Path):
        """
        Prepare and add a path to `_sources` field.

        Extend a relative path to an absolute and canonical path relative
        to `basepath` provided in the constructor of the object, check
        existence and correctness of given file and append to the list of
        `_sources`.

        Parameters
        ----------
        path : Path
            Path to be prepared and added.

        Raises
        ------
        FileNotFoundError
            Raised if a path points to non-existent location.
        TypeError
            Raised if a path points to non-file location.
        """
        full_path = (self._basepath / path).resolve()

        if not full_path.exists():
            raise FileNotFoundError(f"Source file `{full_path}` is missing.")

        if not full_path.is_file():
            raise TypeError(f"Source file `{full_path}` is not a file.")

        self._sources.append(full_path)

    def parse(self, strategy: Strategy) -> Iterator[DatasetEntry]:
        """
        Parse next element from a chosen dataset.

        Parameters
        ----------
        strategy : Strategy
            Strategy for parsing the dataset

        Yields
        ------
        DatasetEntry
            Iterator to the next `DatasetEntry` object.

        Raises
        ------
        ValueError
            Raised if any dataset has not been chosen.
        """
        if self.current_dataset == "":
            raise ValueError(
                "Either dataset was not set or previous dataset run out"
                "of data. Choose another dataset with `current_dataset` "
                "field method before calling `parse()` again."
            )

        datasets = self._load_datasets()

        if self.current_dataset not in datasets:
            raise ValueError(
                f"Dataset `{self.current_dataset}` is not available in the "
                "loaded sources."
            )

        dataset = datasets[self.current_dataset]

        yield from strategy(dataset)

    def _load_datasets(self) -> Dict[str, Dict]:
        """Perform eager loading of YAML configuration.

        Returns
        -------
        Dict[str, Dict]
            Datasets with dataset name as *key* and content of parsed
            YAML configuration files as *value*.
        """
        import yaml

        datasets = {}

        for source in self._sources:
            with open(source, "rt", encoding="utf-8") as fd:
                config = yaml.safe_load_all(fd)

                for dataset in config:
                    dataset_name = list(dataset.keys())[0]
                    dataset_content = dataset[dataset_name]
                    datasets[dataset_name] = dataset_content

        return datasets
