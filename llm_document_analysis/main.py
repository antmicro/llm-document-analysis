# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with scripts used form CLI.
"""
import asyncio
import json
from pathlib import Path
from typing import Annotated, List, Optional

import typer
from rich.pretty import pprint

from llm_document_analysis.chat.llms.base import ChatModel
from llm_document_analysis.chat.llms.model_registry import (
    init_model_from_config,
)
from llm_document_analysis.cli import (
    LOCAL_ID,
    CLICommand,
    config_option,
    create_group_and_app,
    skipped_option,
)
from llm_document_analysis.config import Config, Configurable, Recommended
from llm_document_analysis.db import Database, DocumentInsertQueryDB
from llm_document_analysis.extract.formats import ParserException
from llm_document_analysis.extract.images import ImagePipelineStage
from llm_document_analysis.extract.parsers import Parser
from llm_document_analysis.extract.scraping import (
    download_files,
    expand_patterns,
)
from llm_document_analysis.retrieval.base import Retriever
from llm_document_analysis.retrieval.encoders.base import Encoder
from llm_document_analysis.retrieval.light import LightRAGRetriever
from llm_document_analysis.retrieval.rerankers.base import Reranker
from llm_document_analysis.retrieval.storage.entry import (
    ChatDocumentInsertQuery,
    DocumentEntry,
)
from llm_document_analysis.retrieval.storage.exception import (
    DocumentAlreadyExistsError,
    DocumentNotFoundError,
)
from llm_document_analysis.server.session import Session
from llm_document_analysis.utils.global_types import (
    ModelNames,
    SourceTypes,
)
from llm_document_analysis.utils.logger import Logger
from llm_document_analysis.website.file_store import FileStore
from llm_document_analysis.website.website import (
    Website,
)


@CLICommand(
    [
        Parser,
        ImagePipelineStage,
        Encoder,
        Retriever,
        Database,
        LightRAGRetriever,
        type(Logger),
    ]
)
def scrap(
    sources: List[str],
    sources_type: SourceTypes = SourceTypes.AUTO,
    name: Optional[str] = None,
    download: Optional[bool] = False,
    download_dir: Optional[Path] = ".downloads",
    config: Annotated[Config, config_option] = "llm-analysis.toml",
):
    """
    Looks for files, extracts their content, divides it
    into paragraphs and sentences, calculates embeddings,
    and insert these information to database.

    Parameters
    ----------
    sources : List[str]
        List of glob patterns to find matching files
    sources_type : SourceTypes
        Expected type of sources, used for choosing right parser function
    name : Optional[str]
        Name of the tag under which the given sources will be shared
    download : Optional[bool]
        Treat SOURCES as a list of URLs that will be fetched before processing
    download_dir : Optional[Path]
        Directory to which requested files will be downloaded.
        Applies only if --download is specified.
    config : Annotated[Config, config_option]
        Configuration.

    Raises
    ------
    typer.BadParameter
        Raised when tag name is not valid
    """
    import tqdm

    Logger.setLevel(config.get(type(Logger)).get("verbosity", "WARN"))

    if download:
        try:
            download_dir.mkdir(parents=True, exist_ok=True)
        except Exception as ex:
            Logger.warning(f"Failed to create download directory: {ex}")
            typer.Exit(code=1)
        downloaded = download_files(sources, download_dir)
        Logger.info(
            f"Successfully downloaded {len(downloaded)} "
            f"file{'' if len(downloaded) == 0 else 's'}"
        )
        sources = downloaded
    else:
        sources = expand_patterns(sources)

    db = Database(**config.get(Database), config=config)

    if name:
        from llm_document_analysis.website.backend import ServerWithWorker

        try:
            sources = ServerWithWorker.share(
                name,
                sources,
                Logger,
                server_resources=config.get(Website).get("server_resources"),
            )
        except ValueError:
            raise typer.BadParameter(f'Tag name "{name}"')

    async def scrap_all():
        # LightRAG needs to run everything in one event loop
        if db.lightrag:
            await db.initialize_lightrag()

        # calculate embeddings and insert them
        for source in tqdm.tqdm(sources):
            try:
                doc_id = await db.add_document(
                    DocumentInsertQueryDB(
                        path=str(source),
                        name=source.name,
                        source_type=sources_type,
                        tag=name or "",
                        owner_id=LOCAL_ID,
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
            except ParserException as error:
                Logger.warning(error)
            except DocumentAlreadyExistsError:
                Logger.warning(f"Document already exists: {source}")
            except (ValueError, RuntimeError) as error:
                Logger.warning(
                    "Could not add the document to the database "
                    f"{source}: {error}"
                )

    asyncio.run(scrap_all())


@CLICommand(
    [
        Parser,
        ImagePipelineStage,
        Encoder,
        Retriever,
        Database,
        LightRAGRetriever,
        type(Logger),
    ]
)
def create_components_database(
    path: Path = Path("components.json"),
    config: Annotated[Config, config_option] = "llm-analysis.toml",
):
    """
    Adds component information to the database to allow adding
    documents to context based on the components associated with them.

    Parameters
    ----------
    path: Path
        Path to the file with component to document mapping
    config : Annotated[Config, config_option]
        Configuration.
    """
    Logger.setLevel(config.get(type(Logger)).get("verbosity", "WARN"))
    db = Database(**config.get(Database), config=config)
    if db.lightrag:
        asyncio.run(db.initialize_lightrag())

    with open(path) as f:
        data = json.load(f)

    datasheets = {}
    for id, component in data.items():
        # Get datasheet URL
        if "datasheet" not in component or component["datasheet"] is None:
            continue
        url = component["datasheet"]["url"]
        if not url.endswith(".pdf"):
            if "?" not in url:
                continue
            noargs = url.split("?", 1)[0]
            if not noargs.endswith(".pdf"):
                continue

        # Get component info
        name = component["manufacturingInfo"]["mpn"]
        if "-" in name:
            name = name.split("-")[0]

        info = {
            "device_name": [name],
            "manufacturer": [
                component["manufacturingInfo"]["manufacturer"]["name"]
            ],
            "device_type": [tag["id"] for tag in component["tags"]],
        }

        # Aggregate info on all components described in one datasheet
        if url in datasheets:
            datasheets[url]["ids"].append(id)
            for key, value in info.items():
                extended_list = datasheets[url]["info"][key] + value
                datasheets[url]["info"][key] = list(set(extended_list))
        else:
            datasheets[url] = {"ids": [id], "info": info}

    for url, values in datasheets.items():
        filename = url.split("/")[-1]
        if "?" in filename:
            filename = filename.split("?")[0]

        doc_id = db.storage.get_document_id_by_name(filename)
        if not doc_id:
            Logger.warning(f"Document is not in the database: {url}")
            continue

        for component in values["ids"]:
            db.add_component(name=component, doc_id=doc_id, url=url)

        if db.lightrag:
            asyncio.run(db.add_metadata(filename, values["info"]))
        else:
            db.add_payload(doc_id, values["info"])

    if db.lightrag:
        asyncio.run(db.rag.rag.metadata.index_done_callback())


@CLICommand(
    [
        Parser,
        ImagePipelineStage,
        Encoder,
        Retriever,
        Database,
        LightRAGRetriever,
        type(Logger),
    ]
)
def refresh(
    sources: Optional[List[str]] = None,
    sources_type: SourceTypes = SourceTypes.AUTO,
    force: bool = False,
    config: Annotated[Config, config_option] = "llm-analysis.toml",
):
    """
    Refreshes the indicated documents: removes from the database
    and scraps them again. If no source is indicated, the whole
    database is refreshed.

    Parameters
    ----------
    sources : Optional[List[str]]
        List of glob patterns to find matching files
    sources_type : SourceTypes
        Expected type of sources, used for choosing right parser function
    force: bool
        Whether to update existing documents
    config : Annotated[Config, config_option]
        Configuration.
    """
    import tqdm

    Logger.setLevel(config.get(type(Logger)).get("verbosity", "WARN"))
    db = Database(**config.get(Database), config=config)

    fetched_entries = {
        entry.path: entry for entry in db.get_user_document_entries(LOCAL_ID)
    }
    if sources:

        def ensure(path: str) -> DocumentEntry:
            if entry := fetched_entries.get(path):
                return entry
            raise DocumentNotFoundError(f"Could not find the document: {path}")

        entries = list(map(ensure, sources))
    else:
        entries = list(fetched_entries.values())

    async def refresh_all():
        # LightRAG needs to run everything in one event loop
        if db.lightrag:
            await db.initialize_lightrag()

        for entry in tqdm.tqdm(entries):
            assert entry.id
            try:
                await db.refresh(entry.id, force)
            except (ParserException, DocumentNotFoundError) as error:
                Logger.warning(error)
            except (ValueError, RuntimeError) as error:
                Logger.warning(
                    f"Could not refresh the document {entry.path}: {error}"
                )

    asyncio.run(refresh_all())


@CLICommand(
    [Encoder, Reranker, Retriever, Database, LightRAGRetriever, type(Logger)]
)
def query(
    question: Optional[str] = None,
    n_results: int = 5,
    config: Annotated[Config, config_option] = "llm-analysis.toml",
):
    """
    Searches the database for the closest match to given sentence
    and prints it.

    Parameters
    ----------
    question : Optional[str]
        String for whom the closest match will be found
    n_results : int
        Maximum number of found matches
    config : Annotated[Config, config_option]
        Configuration.
    """
    Logger.setLevel(config.get(type(Logger)).get("verbosity", "WARN"))

    if not question:
        question = typer.prompt("What do you want to ask for?")

    db = Database(**config.get(Database), config=config)

    # look for similar entries
    results, scores, _ = db.query(question, n_results, chat_id=LOCAL_ID)

    for result, score in zip(results, scores):
        print(f">>>>> {result.source} ({score}):\n\n{result.format()}", "\n")


@CLICommand([ChatModel, type(Logger)], configurable=True)
def llm(
    llm_model_name: Annotated[
        ModelNames, Recommended(ModelNames.MISTRAL)
    ] = None,
    question: Optional[str] = None,
    instructions: Optional[str] = None,
    config: Annotated[Config, config_option] = "llm-analysis.toml",
):
    """
    Gives response to one question.

    Uses only LLM without any additional context.

    Parameters
    ----------
    llm_model_name : Annotated[ModelNames, Recommended(ModelNames.MISTRAL)]
        Name of the model
    question : Optional[str]
        Question to be asked
    instructions : Optional[str]
        Additional instruction included into prompt
    config : Annotated[Config, config_option]
        Configuration.

    Raises
    ------
    typer.BadParameter
        Raised when required option was not specified
    """
    Logger.setLevel(config.get(type(Logger)).get("verbosity", "WARN"))
    if llm_model_name is None:
        raise typer.BadParameter("--llm-model-name is required")
    if not question:
        question = typer.prompt("What do you want to ask for?")
    llm = init_model_from_config(llm_model_name.value, config)
    llm.prepare_model()
    response = asyncio.run(llm.generate(question, instructions=instructions))
    print("\nResponse:\n")
    print(response)


@CLICommand(
    [
        Encoder,
        Reranker,
        Retriever,
        Database,
        ChatModel,
        LightRAGRetriever,
        type(Logger),
    ],
    configurable=True,
)
def chat(
    llm_model_name: Annotated[
        ModelNames, Recommended(ModelNames.MISTRAL)
    ] = None,
    questions: Optional[List[str]] = None,
    with_history: bool = True,
    streaming: bool = False,
    config: Annotated[Config, config_option] = "llm-analysis.toml",
):
    """
    Runs chat which uses LLM and additional context information
    from database.

    Parameters
    ----------
    llm_model_name : Annotated[ModelNames, Recommended(ModelNames.MISTRAL)]
        Name of the model
    questions : Optional[List[str]]
        Question to ask model and exit,
        if None chat will wait until next question is provided
    with_history : bool
        Whether chat should include history of conversation
    streaming : bool
        Whether the response should be printed iteratively in chunks
    config : Annotated[Config, config_option]
        Configuration.

    Raises
    ------
    typer.BadParameter
        Raised when required option was not specified
    """
    Logger.setLevel(config.get(type(Logger)).get("verbosity", "WARN"))
    if llm_model_name is None:
        raise typer.BadParameter("--llm-model-name is required")

    Logger.info("Preparing...")

    llm = init_model_from_config(llm_model_name.value, config)
    pprint(config._entries, expand_all=True)

    db = Database(**config.get(Database), config=config)
    if db.lightrag:
        asyncio.run(db.initialize_lightrag())

    session = Session(db=db, id=LOCAL_ID, user_id=LOCAL_ID)
    chat = session.new_chat(
        llm,
        without_history=not with_history,
        id=LOCAL_ID,
        web_ui=False,
        streaming=streaming,
    )
    asyncio.run(chat.start(db, questions))


def _run_server(llm_model_name, config):
    """
    Server setup wrapper for the server cli command.
    """
    from llm_document_analysis.website.backend import (
        ServerWithWorker,
        ensure_frontend_built,
        server_endpoints,
    )
    from llm_document_analysis.website.events import sio

    Logger.setLevel(config.get(type(Logger)).get("verbosity", "WARN"))

    import logging

    import socketio
    from uvicorn import run

    from llm_document_analysis.utils.logger import ServerEndpointFilter

    if llm_model_name is None:
        raise typer.BadParameter("--llm-model-name is required")

    logging.getLogger("uvicorn.access").addFilter(
        ServerEndpointFilter(endpoint="/system_state")
    )
    Logger.info("Starting server...")

    ensure_frontend_built()

    config = Website.attach_web_config(config=config)
    web_app = ServerWithWorker(
        server_endpoints,
        https=config.get(Website).get("https"),
        llm_model_name=llm_model_name,
        expose_local_documents=config.get(Website).get(
            "expose_local_documents"
        ),
        server_resources=config.get(Website).get("server_resources"),
        config=config,
    )

    asgi_app = socketio.ASGIApp(sio, web_app)
    run(
        asgi_app,
        host=config.get(Website).get("host"),
        port=config.get(Website).get("port"),
        log_level=logging._nameToLevel[
            config.get(type(Logger)).get("verbosity", "WARN")
        ],
    )


@CLICommand(
    [
        FileStore,
        Encoder,
        Reranker,
        Retriever,
        Database,
        ChatModel,
        Parser,
        LightRAGRetriever,
        type(Logger),
        Website,
    ],
    configurable=True,
)
def server(
    llm_model_name: Annotated[
        ModelNames, Recommended(ModelNames.MISTRAL)
    ] = None,
    config: Annotated[Config, config_option] = "llm-analysis.toml",
    reload: Optional[bool] = False,
):
    """
    Starts the LLM document analysis server.

    Parameters
    ----------
    llm_model_name : Annotated[ModelNames, Recommended(ModelNames.MISTRAL)]
        Name of the model
    config : Annotated[Config, config_option]
        Configuration.
    reload : Optional[bool]
        Reload server on file change
    """
    if reload:
        import signal
        import threading
        from multiprocessing import Process
        from pathlib import Path

        from rich.console import Console
        from rich.style import Style
        from watchfiles import PythonFilter, watch

        style = Style(color="red", bold=True)
        console = Console(style=style)

        console.print("DEV: Starting dev server...")

        project_dir = Path(__file__).parent.resolve()

        console.print(
            f"DEV: Watching for python file changes in {project_dir}"
        )

        stop_event = threading.Event()

        def start_server():
            proc = Process(target=_run_server, args=[llm_model_name, config])
            proc.start()
            return proc

        def stop_server(proc):
            if proc is None or not proc.is_alive():
                return
            proc.terminate()
            proc.join(timeout=10)
            if proc.is_alive():
                console.print(
                    "DEV: Server did not stop in time, killing it..."
                )
                proc.kill()
                proc.join(timeout=5)

        def handle_signal(signum, frame):
            stop_event.set()

        signal.signal(signal.SIGINT, handle_signal)
        signal.signal(signal.SIGTERM, handle_signal)

        p = start_server()

        try:
            for changes in watch(
                project_dir,
                watch_filter=PythonFilter(),
                stop_event=stop_event,
            ):
                changed_files = ", ".join(
                    set(map(lambda change: change[1], changes))
                )

                console.print(
                    f"Detected changes in {changed_files}, restarting..."
                )

                stop_server(p)
                if stop_event.is_set():
                    break
                p = start_server()
        except KeyboardInterrupt:
            stop_event.set()
        finally:
            console.print("DEV: Stopping dev server...")
            stop_server(p)

    else:
        _run_server(llm_model_name, config)


@CLICommand(
    Configurable.supported(),
    cli_configurables=True,
    use_recommended=True,
)
def create_config(
    path: Path = Path("llm-analysis.toml"),
    config: Annotated[Config, skipped_option] = None,
):
    """
    Creates TOML configuration file.

    Parameters
    ----------
    path : Path
        Path to the configuration
    config : Annotated[Config, skipped_option]
        Configuration.
    """
    content = Config.from_recommended().merge(config).generate_toml()
    path.write_text(content)
    Logger.info(f"Saved config in {path}")


@CLICommand([type(Logger)])
def show_document(
    path: Path,
    config: Annotated[Config, config_option] = "llm-analysis.toml",
):
    """
    Prints parsed contents of the given document.

    Parameters
    ----------
    path : Path
        Path to the document
    config : Annotated[Config, config_option]
        Configuration.
    """
    Logger.setLevel(config.get(type(Logger)).get("verbosity", "WARN"))

    db = Database(**config.get(Database), config=config)
    entries = db.get_user_document_entries(LOCAL_ID)

    if entry := next(filter(lambda x: x.path == str(path), entries), None):
        document = db.get_chat_document(chat_id=LOCAL_ID, doc_id=entry.id)
        for paragraph in document.entries:
            print(" > ".join(paragraph.headings))
            print(paragraph.format())
            print()
    else:
        Logger.warning(f"Document {path} does not exist")


@CLICommand([Database])
def feedback_report(
    path: Path,
    config: Annotated[Config, config_option] = "llm-analysis.toml",
):
    """
    Generates report with chats saved by users.

    Parameters
    ----------
    path: Path
        Path to the file the report should be saved to
    config : Annotated[Config, config_option]
        Configuration.
    """
    db = Database(**config.get(Database), config=config)
    chats = db.get_saved_chats()

    with open(path, "w") as file:
        json.dump(chats, file, ensure_ascii=False)


@CLICommand(
    [Retriever, Database, LightRAGRetriever, type(Logger)],
    configurable=True,
)
def export_knowledge_graph(
    path: Path,
    config: Annotated[Config, config_option] = "llm-analysis.toml",
):
    """
    Exports the knowledge graph built by LightRAG in JSON format.

    Parameters
    ----------
    path: Path
        Path to the file the graph should be saved to
    config : Annotated[Config, config_option]
        Configuration.

    Raises
    ------
    ValueError
        Raised when LightRAG is not used.
    """
    db = Database(**config.get(Database), config=config)
    if not db.lightrag:
        raise ValueError("LightRAG is not used in the current configuration.")

    asyncio.run(db.initialize_lightrag())

    graphs = {}
    labels = asyncio.run(db.rag.rag.get_graph_labels())
    for label in labels:
        graph = asyncio.run(db.rag.rag.get_knowledge_graph(label))
        graphs[label] = graph.model_dump(mode="json")

    with open(path, "w") as file:
        json.dump(graphs, file, ensure_ascii=False, indent=4)


group, app = create_group_and_app(__name__)

if __name__ == "__main__":
    app()
