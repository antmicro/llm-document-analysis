# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""Reduces components-specification.json."""

import asyncio
import io
import json
from pathlib import Path
from typing import Annotated, Any, Callable, Dict, Iterator, List

import typer
import yaml
from kenning.utils.resource_manager import ResourceURI

from llm_document_analysis.extract.formats import ParserResult
from llm_document_analysis.extract.parsers.base import Parser
from llm_document_analysis.retrieval.storage.entry import (
    ChatDocumentInsertQuery,
)


class JsonSpecificationSplitter(Parser, source_type="json_specification"):
    """Splits components-specification.json into paragraphs."""

    @classmethod
    def dfs_dict(cls, d, path=None):
        if path is None:
            path = []

        # Iterate through all keys in the current dictionary
        for key, value in d.items():
            # Add the current key to the path
            current_path = path + [key]

            # If the value is a dictionary, recursively apply DFS on it
            if isinstance(value, dict):
                yield from cls.dfs_dict(value, current_path)
            else:
                # Yield the path and the value
                yield current_path, value

    def _prepare_content(self, raw: io.BufferedReader) -> Any:
        return json.load(raw)

    def _scrap(self, content: Any) -> Iterator[ParserResult]:
        for node in content.get("nodes", []):
            yield ParserResult(
                headings=[],
                raw=".\n\n".join(
                    [
                        " > ".join(path) + ": " + str(value) + ""
                        for path, value in self.dfs_dict(node)
                    ]
                ),
            )


from llm_document_analysis.cli import (  # noqa: E402
    LOCAL_ID,
    CLICommand,
    config_option,
    create_group_and_app,
)
from llm_document_analysis.config import Config  # noqa: E402
from llm_document_analysis.db import (  # noqa: E402
    Database,
    DocumentInsertQueryDB,
)
from llm_document_analysis.retrieval.base import Retriever  # noqa: E402


def reduce_dict(
    content: Dict,
    keys_to_drop: List[str] = ["icon", "maxConnectionsCount", "url"],
    predicate: Callable[[Dict], bool] = None,
    recursive: bool = True,
) -> None:
    """
    Reduces dictionary of components specification.

    Parameters
    ----------
    content : Dict
        Content of the json to reduce
    keys_to_drop : List[str]
        Key patters for dropping
    predicate : Callable[[Dict], bool]
        Predicate for node filtering
    recursive : bool
        Whether the reduction should be recursive
    """
    if not isinstance(content, (dict, list)):
        return
    if isinstance(content, list):
        for v in content[:]:
            if predicate and not predicate(v):
                content.remove(v)
            elif recursive:
                reduce_dict(v, keys_to_drop=keys_to_drop, predicate=predicate)
        return

    for k, v in content.copy().items():
        if predicate and not predicate(v):
            del content[k]
        elif any(map(lambda x: x in k, keys_to_drop)):
            del content[k]
        elif recursive:
            reduce_dict(v, keys_to_drop=keys_to_drop, predicate=predicate)


app = typer.Typer()


@CLICommand()
def minify(source: str, target: Path, selected_nodes_only: bool = False):
    """
    Minifies `components-specification.json`.

    Parameters
    ----------
    source : str
        URI to the source json
    target : Path
        Path to the target json, the minified one
    selected_nodes_only : bool
        If true, selects only those nodes that are defined in the dataset with
        questions.
    """
    content = ResourceURI(source).read_text()
    content = json.loads(content)

    reduce_dict(content)

    if selected_nodes_only:
        components_path = "llm_document_analysis/tests/evaluate_model/data/components-specification.yml"  # noqa: E501
        with open(components_path) as file:
            components = yaml.safe_load(file)["components"]

        def predicate(content):
            if not isinstance(content, Dict):
                return True

            for component in components:
                if all(content.get(k) == v for k, v in component.items()):
                    break
            else:
                return False
            return True

        reduce_dict(content["nodes"], predicate=predicate, recursive=False)

    target.write_text(json.dumps(content))


@CLICommand([Retriever, Database])
def scrap(
    specification_path: Path,
    split_nodes: bool = False,
    config: Annotated[Config, config_option] = "llm-analysis.toml",
):
    """
    Parses `components-specification.json`.

    Parameters
    ----------
    specification_path : Path
        Path to the specification
    split_nodes : bool
        Whether to split nodes into paragraphs
    config : Annotated[Config, config_option]
        Configuration.
    """
    from llm_document_analysis.utils.global_types import SourceTypes

    db = Database(**config.get(Database), config=config)

    source_type = (
        SourceTypes.JSON_SPECIFICATION if split_nodes else SourceTypes.RAW
    )
    doc_id = asyncio.run(
        db.add_document(
            DocumentInsertQueryDB(
                path=str(specification_path),
                name=specification_path.name,
                source_type=source_type,
                tag="",
                owner_id=LOCAL_ID,
            )
        )
    )
    db.add_chat_document(
        ChatDocumentInsertQuery(
            doc_id=doc_id,
            chat_id=LOCAL_ID,
            added_by=LOCAL_ID,
            context=True,
        )
    )


group, app = create_group_and_app(__name__)

if __name__ == "__main__":
    app()
