# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
FastAPI-based web application with endpoints definitions.
"""
import asyncio
import io
import json
import logging
import mimetypes
import os
import queue
import shutil
import signal
import subprocess
import traceback
import urllib
import urllib.parse
from collections.abc import Coroutine
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import localtime, strftime
from typing import (
    Any,
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Iterable,
    TypeVar,
)
from uuid import uuid4

import socketio
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
)
from fastapi import status as Status
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import llm_document_analysis.website.worker as worker
from llm_document_analysis.config import Config
from llm_document_analysis.extract.parsers.base import Parser
from llm_document_analysis.retrieval.storage.entry import ChatId, DocId
from llm_document_analysis.utils.global_types import ModelNames
from llm_document_analysis.website.events import sio
from llm_document_analysis.website.file_store import FileStore
from llm_document_analysis.website.message_types import (
    ChatDescription,
    ChatFeedback,
    ClientStatusCode,
    EncodedTokenItem,
    ManageChatDocs,
    ManageChatTag,
    ManageUserDocs,
    NewFileDescription,
    PromptItem,
    ResponseChatDocumentInfo,
    ResponseFileActions,
    ResponseHistoryEntry,
    ResponseItem,
    ResponseOptions,
    ResponseTypeOptions,
    SystemItem,
    SystemMessageType,
    TokenItem,
    UserDescription,
)
from llm_document_analysis.website.sessions import (
    ALGORITHM,
    JWT_SECRET,
    REFRESH_KEY,
    SESSION_KEY,
    TOKEN_KEY,
    InMemorySessions,
)
from llm_document_analysis.website.system_state import SystemState
from llm_document_analysis.website.worker import (
    ExceptionHandler,
    FatalException,
    RecoverableException,
    TaskType,
    WorkerFuncArgs,
    add_request,
    run_background_communication,
    stop_all,
)

DIST_PATH = Path(__file__).parent.resolve() / "frontend"
LLM_INTERFACE_PATH = Path(__file__).resolve().parents[2] / "llm-interface"
ACCESS_TOKEN_EXPIRE_MINUTES = 10
SESSION_EXPIRE_MINUTES = 180
BACKGROUND_TASKS_CLEANUP_MINUTES = 2
ERROR_COOLDOWN_MINUTES = 5
LOGGER = logging.getLogger("uvicorn.asgi")

MAPPING_TASK_TO_STATUS = {
    "in_queue": {
        TaskType.NEW_SESSION: ClientStatusCode.NEW_SESSION_QUEUE,
        TaskType.ADD_CHAT_DOCS: ClientStatusCode.CONTEXT_QUEUE,
        TaskType.ADD_USER_DOCS: ClientStatusCode.CONTEXT_QUEUE,
        TaskType.LOAD_CHAT_DOCS: ClientStatusCode.LOAD_QUEUE,
        TaskType.UNLOAD_CHAT_DOCS: ClientStatusCode.UNLOAD_QUEUE,
        TaskType.REFRESH_USER_DOCS: ClientStatusCode.REFRESH_QUEUE,
        TaskType.REMOVE_CHAT_DOCS: ClientStatusCode.REMOVE_QUEUE,
        TaskType.REMOVE_USER_DOCS: ClientStatusCode.REMOVE_QUEUE,
        TaskType.PROMPT: ClientStatusCode.PROMPT_QUEUE,
    },
    "in_progress": {
        TaskType.NEW_SESSION: ClientStatusCode.NEW_SESSION,
        TaskType.ADD_CHAT_DOCS: ClientStatusCode.CONTEXT,
        TaskType.ADD_USER_DOCS: ClientStatusCode.CONTEXT,
        TaskType.LOAD_CHAT_DOCS: ClientStatusCode.LOAD,
        TaskType.UNLOAD_CHAT_DOCS: ClientStatusCode.UNLOAD,
        TaskType.REFRESH_USER_DOCS: ClientStatusCode.REFRESH,
        TaskType.REMOVE_CHAT_DOCS: ClientStatusCode.REMOVE,
        TaskType.REMOVE_USER_DOCS: ClientStatusCode.REMOVE,
        TaskType.PROMPT: ClientStatusCode.PROMPT,
    },
}

T = TypeVar("T", bound=type[BaseModel] | None)
T_r = TypeVar("T_r", bound=type[list] | type[BaseModel])
RedirectedFunc = Callable[["ServerWithWorker"], TaskType]
RedirectWrapperFunc = Callable[
    ["ServerWithWorker", Request, T], Coroutine[Any, Any, T_r]
]
RedirectFunc = Callable[[RedirectedFunc], RedirectWrapperFunc[T, T_r]]


def ensure_frontend_built() -> bool:
    """
    Make sure the Web UI bundle is available, building it when missing.

    The ``llm-interface`` bundle is a build artifact that is not tracked in
    version control. Before the backend serves it, check for the built
    bundle and build it through the ``llm-interface`` npm project when it is
    absent. The build is skipped entirely when the bundle is already present.

    Returns
    -------
    bool
        True when the bundle is available to serve, False otherwise.
    """
    bundle = DIST_PATH / "llm.iife.js"
    if bundle.is_file():
        return True

    if not (LLM_INTERFACE_PATH / "package.json").is_file():
        LOGGER.warning(
            "Web UI bundle '%s' is missing and the 'llm-interface' project "
            "was not found at '%s'; the Web UI will not be served.",
            bundle,
            LLM_INTERFACE_PATH,
        )
        return False

    npm = shutil.which("npm")
    if npm is None:
        LOGGER.error(
            "Web UI bundle '%s' is missing but 'npm' was not found on PATH. "
            "Install Node.js or build the frontend manually with "
            "'npm --prefix '%s' run deploy'.",
            bundle,
            LLM_INTERFACE_PATH,
        )
        return False

    LOGGER.info("Web UI bundle missing - building 'llm-interface' ...")
    vite_installed = (
        LLM_INTERFACE_PATH / "node_modules" / "vite" / "package.json"
    ).is_file()
    try:
        if not vite_installed:
            LOGGER.info("Installing frontend dependencies ...")
            subprocess.run([npm, "ci"], cwd=LLM_INTERFACE_PATH, check=True)
        subprocess.run(
            [npm, "run", "deploy"], cwd=LLM_INTERFACE_PATH, check=True
        )
    except subprocess.CalledProcessError as exc:
        LOGGER.error(
            "Failed to build the Web UI (exit code %s). Build it manually "
            "with 'npm --prefix '%s' run deploy'.",
            exc.returncode,
            LLM_INTERFACE_PATH,
        )
        return False

    if bundle.is_file():
        LOGGER.info("Web UI bundle built at '%s'.", bundle)
        return True

    LOGGER.error("Frontend build finished but '%s' is still missing.", bundle)
    return False


class SharedTagNotFound(Exception):
    """Exception raised when the requested shared tag does not exist."""

    ...


class Endpoints:
    """
    Class associating methods with endpoints, apps and methods.
    """

    # Request types available in FastAPI
    REQUEST_TYPES = [
        "get",
        "head",
        "post",
        "put",
        "delete",
        "options",
        "trace",
        "patch",
    ]

    def __init__(
        self, endpoints: dict[tuple[str, str], tuple[str, str]] | None = None
    ):
        """
        Creates object with predefined endpoints.

        Parameters
        ----------
        endpoints : dict[tuple[str, str], tuple[str, str]] | None
            Predefined endpoints
        """
        # Maps (app, endpoint) to (method, function)
        self.endpoints = {} if endpoints is None else endpoints

    def register_method(
        self, endpoint: str, app: str = "", method: str = "get"
    ) -> Callable:
        """
        Decorator registering methods as endpoints.

        Parameters
        ----------
        endpoint : str
            Name of the endpoint
        app : str
            Name of the app, which contains the endpoint
        method : str
            Type of the request for the endpoint

        Returns
        -------
        Callable
            Decorator registering the method
        """
        assert (
            method in self.REQUEST_TYPES or method == "websocket"
        ), f"FastAPI support following request types: {self.REQUEST_TYPES}"

        def _decorator(func: Callable):
            self.endpoints[(app, endpoint)] = (method, func.__name__)
            return func

        return _decorator


server_endpoints = Endpoints()


class ServerWithWorker(FastAPI):
    """
    The server class containing mechanisms for session management
    and worker running on separate process.
    """

    DEFAULT_APP = ""
    SESSION_APP = "/session"
    SHARED_RESOURCES = "shared"
    # Default path to the directory for storing uploaded files
    DEFAULT_SERVER_RESOURCES = Path("./server_resources")

    def __init__(
        self,
        endpoints: Endpoints,
        llm_model_name: ModelNames | None = None,
        title: str = "LLM document analysis",
        frontend_dir: Path = DIST_PATH,
        https: bool = False,
        system_state_ttl: float = 1.0,
        polling_time: float = 0.2,
        error_cooldown: int = 60 * ERROR_COOLDOWN_MINUTES,
        expose_local_documents: bool = False,
        server_resources: Path = DEFAULT_SERVER_RESOURCES,
        config: Config | None = None,
    ):
        """
        Prepares the server instance.

        Parameters
        ----------
        endpoints : Endpoints
            Object with endpoints definition
        llm_model_name : ModelNames | None
            Name of the model
        title : str
            Server title - displayed at browser's tab
        frontend_dir : Path
            Directory containing static files (e.g. with frontend)
        https : bool
            Whether HTTPS is used - this secures cookies' values
        system_state_ttl : float
            Amount of seconds `/system_state` request is cached.
        polling_time : float
            Amount of seconds that determines server reaction time on observed
            events
        error_cooldown : int
            Amount of seconds between two server errors for the latter to be
            handled. If time does not exceed the given interval, the server
            stops
        expose_local_documents : bool
            Adds documents with local user to web chat context
        server_resources : Path
            Path to the directory for storing uploaded files
        config : Config | None
            Configuration
        """
        super().__init__(title=title, lifespan=self.lifespan)
        self.https = https

        self.sessions = InMemorySessions()
        # [session_id, ChatId]
        self.session_stream_queues: dict[
            tuple[str, ChatId], asyncio.Queue
        ] = {}
        self._stream_distributor_task: asyncio.Task | None = None

        global _register_session
        _register_session = self._register_session

        class WebSocketEvents(socketio.AsyncNamespace):
            """
            Internal class defining events handled by SocketIO
            WebSocket communication.
            """

            def __init__(
                self,
                sessions: InMemorySessions,
                namespace: str | None = None,
            ):
                super().__init__(namespace)
                self.sessions = sessions

            async def on_connect(
                self, sid: str, environ, auth: dict[str, str]
            ):
                """
                SocketIO event to handle connecting a new client via websocket.
                """
                LOGGER.info(
                    "Received a new connection for the session with"
                    " session_id = %s.",
                    auth["session_id"],
                )

                self.session_id = auth["session_id"]
                if not self.session_id:
                    raise ValueError(
                        "The websocket connection has received empty "
                        "socket_id. Cannot establish connection without "
                        " associating a connection with some session."
                    )

                associated_session = self.sessions.data.get(self.session_id)
                if not associated_session:
                    LOGGER.info(
                        "Session for WebSocket communication is missing. "
                        "Registering a new session with session_id "
                        f"`{self.session_id}`."
                    )
                    _register_session(session_id=self.session_id)

                await self.sessions.add_connection(
                    session_id=self.session_id,
                    socket_id=sid,
                )

            async def on_disconnect(self, sid: str):
                """
                SocketIO event to handle disconnecting a client via websocket.
                """
                LOGGER.info("Client with socket ID %s has disconnected.", sid)
                await self.sessions.remove_connection(
                    session_id=self.session_id, socket_id=sid
                )

        websocket_events = WebSocketEvents(
            sessions=self.sessions, namespace="/"
        )
        sio.register_namespace(websocket_events)

        self.llm_model_name = llm_model_name
        self.config = config or Config({})
        self.store = FileStore(**self.config.get(FileStore))
        self.expose_local_documents = expose_local_documents

        self.static_files = StaticFiles(directory=frontend_dir, html=True)
        self.app_session = FastAPI()
        self.app_session.middleware("http")(self.validate_session)
        # catch_exception has to be the last middleware registered
        # to ensure it can catch all exceptions, from endpoints
        # and other middlewares
        self.app_session.middleware("http")(self.catch_exceptions)
        self.server_resources = Path(
            server_resources or self.DEFAULT_SERVER_RESOURCES
        )
        self.server_resources.mkdir(parents=True, exist_ok=True)

        self.register_endpoints(
            endpoints,
            {
                self.DEFAULT_APP: self,
                self.SESSION_APP: self.app_session,
            },
        )

        self.mount(self.SESSION_APP, self.app_session)
        # Mount frontend path, has to be at the end of the endpoint
        self.mount("/", self.static_files, name="static")

        self.system_state = SystemState(system_state_ttl)
        self.polling_time = polling_time
        worker.ERROR_COOLDOWN = error_cooldown

        self.background_tasks = set()

        self.to_update = queue.Queue()

    @staticmethod
    def _is_valid_tag(name: str) -> bool:
        """
        Check whether tag name is valid.

        Parameters
        ----------
        name : str
            Tag name

        Returns
        -------
        bool
            True if the tag name is valid
        """
        non_alnum = "-._~()'\"!*"
        return all(c.isalnum() or c in non_alnum for c in name)

    @classmethod
    def share(
        cls,
        tag: str,
        sources: list[str],
        logger: logging.Logger,
        server_resources: Path = DEFAULT_SERVER_RESOURCES,
    ) -> list[str]:
        """
        Create shared resources.

        Parameters
        ----------
        tag : str
            Name of the tag
        sources : list[str]
            Sources to share
        logger : logging.Logger
            Object creating logs
        server_resources : Path
            Path to the directory for storing uploaded files

        Returns
        -------
        list[str]
            New paths under server resources

        Raises
        ------
        ValueError
            Raised when tag name is not valid
        """
        if not cls._is_valid_tag(tag):
            raise ValueError

        server_resources = Path(
            server_resources or cls.DEFAULT_SERVER_RESOURCES
        )
        shared_tag = server_resources / cls.SHARED_RESOURCES / tag
        shared_tag.mkdir(parents=True, exist_ok=True)

        new_sources = []
        for source in map(Path, sources):
            if not source.is_file():
                logger.warning(f"Invalid file: {source}")
                continue
            new_source = shared_tag / source.name
            if new_source.is_file():
                logger.warning(
                    f'Overwriting "{tag}/{source.name}"'
                    "link to a shared document"
                )
                new_source.unlink()

            new_sources.append(str(new_source))
            new_source.symlink_to(source.resolve())

        return new_sources

    @staticmethod
    def _is_valid_tag(name: str) -> bool:
        """
        Check whether tag name is valid.

        Parameters
        ----------
        name : str
            Tag name

        Returns
        -------
        bool
            True if the tag name is valid
        """
        non_alnum = "-._~()'\"!*"
        return all(c.isalnum() or c in non_alnum for c in name)

    def _add_updates_to_queue(
        self, status_updates: list[tuple[str, ClientStatusCode]]
    ):
        for status_update in status_updates:
            self.to_update.put(status_update)

    def add_request_sync(
        self,
        type_: TaskType,
        session_id: str | None,
        content: WorkerFuncArgs,
    ) -> asyncio.Future:
        """
        Wrapper for adding requests.

        Parameters
        ----------
        type_ : TaskType
            Type of the request
        session_id : str | None
            ID of the session (not required only for TaskType.CLEANUP)
        content : WorkerFuncArgs
            Content of the request, depends on type_

        Returns
        -------
        asyncio.Future
            A Future object that resolves to a response after processing the
            request
        """
        # Create future for task
        task_future, _ = add_request(type_, session_id, content)

        # Update status and notify that the task is enqueued
        if status := MAPPING_TASK_TO_STATUS["in_queue"].get(type_):
            self._add_updates_to_queue(
                self.sessions.update_status(session_id, status)
            )

        # Callback to be called right after the future is processed
        task_future.add_done_callback(
            lambda _: self.sessions.update_status(session_id)
        )
        return task_future

    async def add_request(
        self,
        type_: TaskType,
        session_id: str | None,
        content: WorkerFuncArgs,
    ) -> Any:
        """
        Wrapper for adding requests.

        Parameters
        ----------
        type_ : TaskType
            Type of the request
        session_id : str | None
            ID of the session (not required only for TaskType.CLEANUP)
        content : WorkerFuncArgs
            Content of the request, depends on type_

        Returns
        -------
        Any
            Response after request processing

        Raises
        ------
        HTTPException
            Raised when the server is stopped
        """
        # Create future for task
        task_future, future_uuid = add_request(type_, session_id, content)

        # Update status and notify that the task is enqueued
        if status := MAPPING_TASK_TO_STATUS["in_queue"].get(type_):
            self._add_updates_to_queue(
                self.sessions.update_status(session_id, status)
            )

        try:
            # If a server has to notify that a task is in progress,
            # await until processing starts
            if status := MAPPING_TASK_TO_STATUS["in_progress"].get(type_):
                while True:
                    if (
                        future_uuid == worker.SHARED_DICT["current_uuid"]
                        or future_uuid not in worker.FUTURE_RESULTS.keys()
                    ):
                        self._add_updates_to_queue(
                            self.sessions.update_status(session_id, status)
                        )
                        break
                    await asyncio.sleep(self.polling_time)
            result = await task_future
            self._add_updates_to_queue(self.sessions.update_status(session_id))
            return result
        except asyncio.CancelledError:
            raise HTTPException(
                status_code=Status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="The server is no longer available",
            )

    async def _stream_distributor(self):
        """
        Background task that demultiplexes the shared multiprocessing pipe
        into per-(session_id, chat_id) asyncio.Queues.

        Items for a given (session_id, chat_id) are delivered in the order
        received, no ordering is guaranteed across keys.
        """
        try:
            while True:
                item = await asyncio.to_thread(worker.read_stream_conn.recv)
                session_id = item.get("session_id")
                chat_id = item.get("chat_id")
                key = (session_id, chat_id)

                if key in self.session_stream_queues:
                    await self.session_stream_queues[key].put(item)
        except (EOFError, OSError):
            LOGGER.debug("Pipe connection closed.")
        except asyncio.CancelledError:
            LOGGER.debug("Stream distributor task cancelled.")

    async def _unblock_stream_queues(self):
        """
        Unblock any read_stream generators waiting on session queues
        by putting a sentinel stop item.
        """
        for (
            session_id,
            chat_id,
        ), stream in self.session_stream_queues.items():
            await stream.put(
                {
                    "session_id": session_id,
                    "chat_id": chat_id,
                    "content": "stop",
                }
            )

    async def emit_status_updates(self):
        """
        Periodically emit status updates to
        the connection client via SocketIO WebSockets.
        """
        while True:
            while not self.to_update.empty():
                status_update = self.to_update.get()
                socket_id, status = status_update

                await sio.emit(
                    event="update_status",
                    data=str(status.value),
                    to=socket_id,
                )
                LOGGER.debug(
                    "Status update was emitted. To client (socket_id): %s. "
                    "New status: %s.",
                    socket_id,
                    status.name,
                )

            await asyncio.sleep(self.polling_time)

    def setup_model(self):
        """
        Endpoint setting up session manager.
        """
        if self.llm_model_name is None:
            raise ValueError("self.llm_model_name has to be defined")
        llm_parameters = [
            self.llm_model_name.value,
            self.config,
        ]

        self.sessions.set_default_status(ClientStatusCode.PREPARING)
        self._add_updates_to_queue(self.sessions.broadcast())

        def callback(task):
            self.sessions.set_default_status(ClientStatusCode.CONNECTED)
            self.components = task.result().components
            self._add_updates_to_queue(
                self.sessions.broadcast(
                    predicate=lambda x: x.status == ClientStatusCode.PREPARING
                )
            )

        future = add_request(TaskType.SETUP, None, llm_parameters)[0]
        future.add_done_callback(callback)
        return future

    @server_endpoints.register_method(
        "/new_session", DEFAULT_APP, method="post"
    )
    async def new_session(
        self, request: Request, body: UserDescription, response: Response
    ) -> TokenItem:
        """
        Endpoint creating new session.

        Parameters
        ----------
        request : Request
            Object containing request metadata
        body : UserDescription
            User ID
        response : Response
            Object containing response metadata

        Returns
        -------
        TokenItem
            Generated token representing session
        """
        valid_session, _, session_id = self.sessions.validate_session(request)
        LOGGER.debug(f"New session: {session_id}, valid: {valid_session}")

        if valid_session:
            token_item = TokenItem(
                id=session_id,
                token_age=ACCESS_TOKEN_EXPIRE_MINUTES * 60,
                session_age=SESSION_EXPIRE_MINUTES * 60,
            )
        else:
            full_token_item = self.setup_new_tokens(session_id)
            self.attach_tokens(full_token_item, response)
            token_item = TokenItem(
                id=full_token_item.id,
                token_age=full_token_item.token_age,
                session_age=full_token_item.session_age,
            )
            session_id = token_item.id

        user_id = body.id if body.id != "placeholder" else session_id

        future = self.add_request_sync(
            TaskType.NEW_SESSION, session_id, user_id
        )
        self.create_background_task(future)

        session_path = self.server_resources / session_id
        session_path.mkdir(parents=True, exist_ok=True)

        return token_item

    @server_endpoints.register_method("/new_chat", SESSION_APP)
    async def new_chat(self, request: Request) -> ChatDescription:
        """
        Endpoint creating new chat.

        Parameters
        ----------
        request : Request
            Object containing request metadata

        Returns
        -------
        ChatDescription
            New chat id
        """
        session_id = request.cookies.get(SESSION_KEY)
        chat = await self.add_request(TaskType.NEW_CHAT, session_id, None)
        if self.expose_local_documents:
            await self.add_request(
                TaskType.ADD_LOCAL_DOCS, session_id, chat.id
            )
        return chat

    @server_endpoints.register_method(
        "/remove_chat", SESSION_APP, method="post"
    )
    async def remove_chat(
        self, request: Request, body: ChatDescription
    ) -> bool:
        """
        Endpoint removing a chat.

        Parameters
        ----------
        request : Request
            Object containing request metadata
        body : ChatDescription
            Chat ID

        Returns
        -------
        bool
            Indication that chat was removed
        """
        session_id = request.cookies.get(SESSION_KEY)
        await self.add_request(TaskType.REMOVE_CHAT, session_id, body.id)
        return True

    @server_endpoints.register_method("/prompt", SESSION_APP, method="post")
    async def receive_prompt(
        self, request: Request, body: PromptItem
    ) -> ResponseHistoryEntry:
        """
        Endpoint generating response to the prompt.

        Parameters
        ----------
        request : Request
            Object containing request metadata
        body : PromptItem
            Received dictionary with prompt

        Returns
        -------
        ResponseHistoryEntry
            Response with generated entry or error
        """
        session_id = request.cookies.get(SESSION_KEY)
        self.sessions.update_status(session_id, ClientStatusCode.PROMPT_QUEUE)
        return await self.add_request(
            TaskType.PROMPT, session_id, (body.chat_id, [body.prompt])
        )

    @server_endpoints.register_method("/streaming", SESSION_APP, method="post")
    async def stream_response(
        self, request: Request, body: PromptItem
    ) -> StreamingResponse:
        """
        Endpoint generating a streaming response to the prompt.

        Parameters
        ----------
        request : Request
            Object containing request metadata
        body : PromptItem
            Received dictionary with prompt

        Returns
        -------
        StreamingResponse
            Response stream
        """
        session_id = request.cookies.get(SESSION_KEY)
        chat_id = body.chat_id
        key = (session_id, chat_id)
        self.session_stream_queues[key] = asyncio.Queue()

        self.sessions.update_status(session_id, ClientStatusCode.PROMPT_QUEUE)

        self.create_background_task(
            self.add_request(
                TaskType.STREAMING, session_id, (chat_id, [body.prompt])
            )
        )

        return StreamingResponse(
            self.read_stream(session_id, chat_id),
            media_type="text/plain",
        )

    async def read_stream(self, session_id: str, chat_id: ChatId):
        key = (session_id, chat_id)
        queue = self.session_stream_queues[key]

        try:
            while True:
                item = await queue.get()
                content = item.get("content")

                if content == "stop":
                    break

                yield content + "\n"

                if json.loads(content).get("type") == "stop":
                    break
        finally:
            if self.session_stream_queues.get(key) is queue:
                self.session_stream_queues.pop(key)

    @server_endpoints.register_method(
        "/capabilities", SESSION_APP, method="post"
    )
    async def check_capabilities(
        self, request: Request, body: ChatDescription
    ) -> JSONResponse:
        """
        Checks the capabilities of the loaded model.

        Parameters
        ----------
        request : Request
            Object containing request metadata
        body : ChatDescription
            Chat ID

        Returns
        -------
        JSONResponse
            Response with model capabilities
        """
        session_id = request.cookies.get(SESSION_KEY)
        return await self.add_request(
            TaskType.CHECK_CAPABILITIES, session_id, body.id
        )

    @server_endpoints.register_method(
        "/switch_model", SESSION_APP, method="post"
    )
    async def switch_model(self, request: Request, body: PromptItem) -> bool:
        """
        Switches the model used to generate responses.
        Only available for OpenAI API LLMs.

        Parameters
        ----------
        request : Request
            Object containing request metadata
        body: PromptItem
            Object containing name of the model and chat ID.

        Returns
        -------
        bool
            Indication that model was switched
        """
        session_id = request.cookies.get(SESSION_KEY)
        await self.add_request(
            TaskType.SWITCH_MODEL,
            session_id,
            (body.prompt, body.chat_id),
        )
        return True

    @server_endpoints.register_method(
        "/get_chat_list", SESSION_APP, method="post"
    )
    async def get_chat_list(
        self, request: Request, body: UserDescription
    ) -> JSONResponse:
        """
        Gets a list of chat IDs owned by the user.

        Parameters
        ----------
        request : Request
            Object containing request metadata
        body : UserDescription
            User ID

        Returns
        -------
        JSONResponse
            Response with a list of user chats
        """
        session_id = request.cookies.get(SESSION_KEY)
        return await self.add_request(TaskType.CHAT_LIST, session_id, body.id)

    @server_endpoints.register_method(
        "/get_chat_content", SESSION_APP, method="post"
    )
    async def get_chat_content(
        self, request: Request, body: ChatDescription
    ) -> JSONResponse:
        """
        Gets history and context of a given chat.

        Parameters
        ----------
        request : Request
            Object containing request metadata
        body : ChatDescription
            Chat ID

        Returns
        -------
        JSONResponse
            Response with chat history and documents
        """
        session_id = request.cookies.get(SESSION_KEY)
        return await self.add_request(
            TaskType.CHAT_CONTENT, session_id, body.id
        )

    @server_endpoints.register_method("/feedback", SESSION_APP, method="post")
    async def save_feedback(
        self, request: Request, body: ChatFeedback
    ) -> bool:
        """
        Saves chat with user feedback.

        Parameters
        ----------
        request : Request
            Object containing request metadata
        body : ChatFeedback
            Chat ID

        Returns
        -------
        bool
            Indication that feedback was saved
        """
        session_id = request.cookies.get(SESSION_KEY)
        await self.add_request(
            TaskType.SAVE_FEEDBACK,
            session_id,
            (body.id, body.feedback),
        )
        return True

    @server_endpoints.register_method("/system_state", DEFAULT_APP)
    def system_state(self, request: Request) -> SystemItem:
        """
        Endpoint sending system state information.

        Parameters
        ----------
        request : Request
            Object containing request metadata

        Returns
        -------
        SystemItem
            Response with system state parameters
        """
        system_item = self.system_state.get_system_info(LOGGER)
        LOGGER.debug(system_item.message)
        return system_item

    def _split_url_to_pdf(self, url: str) -> tuple[str, str]:
        """
        Split URL to a PDF file to domain name and filename.

        Parameters
        ----------
        url : str
            Decoded URL to a PDF file.

        Returns
        -------
        tuple[str, str]
            Tuple of domain name nad filename (with a file extension).

        Raises
        ------
        SyntaxError
            Raised if a domain name or filename could not be extracted from
            a supplied URL.
        """
        extension = "pdf"

        parse_result = urllib.parse.urlparse(url=url)
        domain = parse_result.hostname
        if domain == "" or domain is None:
            raise SyntaxError(
                f"Could not find domain name in the URL: {url}. "
                f"Provide a proper URL to a {extension.upper()} file."
            )
        domain = domain.replace(".", "_")

        path_elements = parse_result.path
        if path_elements == "":
            raise SyntaxError(
                f"Could not find filename in the URL: {url}. "
                f"Provide a proper URL to a {extension.upper()} file."
            )

        url_query = parse_result.query

        path_elements = path_elements.split("/")
        filename = path_elements[-1].lower()

        if not filename.endswith("." + extension) and not url_query.endswith(
            "." + extension
        ):
            raise SyntaxError(
                "Provided URL points to a non-PDF file. "
                "Provide a link to a PDF file."
            )

        return domain, filename

    @staticmethod
    def _unpack_file(file: File) -> tuple[io.IOBase, str]:
        return file.file, file.filename

    @staticmethod
    async def _chain_async(iterators: Iterable[AsyncIterator]):
        for iterator in iterators:
            async for value in iterator:
                yield value

    async def receive_files_from_fp(
        self,
        files: list[io.IOBase],
        filenames: list[str],
        tags: list[str],
        file_types: list[str],
    ) -> AsyncIterator[NewFileDescription]:
        """
        Create files from the FileStore and compose information for the worker
        about new files.

        Parameters
        ----------
        files : list[io.IOBase]
            List of corresponding file contents.
        filenames : list[str]
            List of corresponding filenames.
        tags : list[str]
            List of corresponding tags.
        file_types : list[str]
            List of corresponding types.

        Yields
        ------
        NewFileDescription
            Information for the worker about new file
        """
        files_data = list(zip(files, filenames, tags, file_types))
        received = [
            (filename, tag, file_type)
            for _, filename, tag, file_type in files_data
        ]
        LOGGER.info(f"Received files: {received}")

        for file, filename, tag, file_type in files_data:
            yield NewFileDescription(
                path=(await self.store.add_from_fp(file)).path,
                file_type=file_type,
                tag=tag,
                name=filename,
            )

    async def receive_files_from_tag(
        self, tag: str
    ) -> AsyncIterator[NewFileDescription]:
        """
        Receive a shared files under the given tag.

        Parameters
        ----------
        tag : str
            Tag of the documents

        Yields
        ------
        NewFileDescription
            Information for the worker about new file

        Raises
        ------
        ValueError
            Raised when a given tag does not exist
        """
        shared_tag = self.server_resources / self.SHARED_RESOURCES / tag
        if not shared_tag.is_dir():
            raise SharedTagNotFound

        LOGGER.info(f"Loading files from `{tag}` tag.")

        for file_path in filter(Path.is_file, shared_tag.iterdir()):
            yield NewFileDescription(
                path=file_path,
                file_type="auto",
                tag=tag,
                name=file_path.name,
            )

    async def receive_pdf_file_from_url(
        self,
        urls: list[str],
        tags: list[str],
        file_types: list[str],
    ) -> AsyncIterator[NewFileDescription]:
        """
        Receive a PDF file from an URL.

        Receive a PDF document from a provided URL directly to a file.
        Each server under URL has to respond in 15 seconds at most.

        Parameters
        ----------
        urls : list[str]
            List of URLs to receive.
        tags : list[str]
            List of tags corresponding to documents. Order matters.
        file_types : list[str]
            List of files types. Should contain only values 'pdf'.

        Yields
        ------
        NewFileDescription
            Information for the worker about new file
        """
        import requests

        downloaded = 0
        for url, tag, file_type in zip(urls, tags, file_types):
            domain, filename = self._split_url_to_pdf(url=url)
            date = strftime("%Y_%m_%d", localtime())
            new_filename = f"{domain}_{date}_{filename}"

            response = requests.get(url=url, timeout=30)
            if response.status_code != 200:
                if response.status_code == 403:
                    LOGGER.warning(
                        "Access to the file under URL `%s` is forbidden. "
                        "Skipping.",
                        url,
                    )
                else:
                    LOGGER.warning(
                        "There is no file under URL `%s` does not exist."
                        " Skipping.",
                        url,
                    )
                continue

            # Download a PDF file
            file_entry = await self.store.add_from_url(url=url)
            LOGGER.info(
                "The file has been downloaded from %s. Its name will be %s",
                url,
                new_filename,
            )

            yield NewFileDescription(
                path=file_entry.path,
                file_type=file_type,
                tag=tag,
                name=new_filename,
            )
            downloaded += 1

        if downloaded:
            LOGGER.info(f"Successfully downloaded {downloaded} PDF files")

    #########################
    # Manage user documents #
    #########################

    @server_endpoints.register_method(
        "/add_component", SESSION_APP, method="post"
    )
    async def add_component(
        self,
        request: Request,
        body: PromptItem,
    ) -> ResponseFileActions:
        """
        Endpoint receiving the name of a component.
        The document associated with the component is added to chat context.

        Parameters
        ----------
        request : Request
            Object containing request metadata.
        body: PromptItem
            Object containing name of the component and chat ID.

        Returns
        -------
        ResponseFileActions
            Response with confirmation or error.
        """
        session_id = request.cookies.get(SESSION_KEY)
        return await self.add_request(
            TaskType.ADD_COMPONENT,
            session_id,
            (body.prompt, body.chat_id),
        )

    @server_endpoints.register_method(
        "/remove_component", SESSION_APP, method="post"
    )
    async def remove_component(
        self,
        request: Request,
        body: PromptItem,
    ) -> ResponseFileActions:
        """
        Endpoint receiving the name of a component.
        The document associated with the component is removed from chat.

        Parameters
        ----------
        request : Request
            Object containing request metadata.
        body: PromptItem
            Object containing name of the component and chat ID.

        Returns
        -------
        ResponseFileActions
            Response with confirmation or error.
        """
        session_id = request.cookies.get(SESSION_KEY)
        return await self.add_request(
            TaskType.REMOVE_COMPONENT,
            session_id,
            (body.prompt, body.chat_id),
        )

    @server_endpoints.register_method(
        "/add_user_docs", SESSION_APP, method="post"
    )
    async def add_user_docs(
        self,
        request: Request,
        tags: list[str],
        file_types: list[str] = [],
        files: list[UploadFile] = [],
        urls: list[str] = [],
        chat_id: ChatId = Form(None),
    ) -> ResponseFileActions:
        """
        Endpoint receiving files with context information.

        Parameters
        ----------
        request : Request
            Object containing request metadata.
        tags: list[str]
            List of corresponding tags. If no `files` and `urls` are provided,
            then shared documents under the given tags are loaded
        file_types : list[str]
            List of corresponding types.
        files : list[UploadFile]
            List of uploaded files. Required if `urls` and `tags` are not
            provided.
        urls : list[str]
            List of URLs to PDFs. Required if `files` and `tags` are not
            provided. By default, an empty list.
        chat_id : ChatId
            In case it is provided, the document is added to the chat
            automatically

        Returns
        -------
        ResponseFileActions
            Response with confirmation or error if files were uploaded.
            List with references to uploaded files if URLs were provided.

        Raises
        ------
        HTTPException
            If neither urls, files, nor tags have been provided.
            If when provided with urls or files, the lists of corresponding
                file_types or tags are not the same length.
        """
        session_id = request.cookies.get(SESSION_KEY)

        # Validate params integrity:
        if not (urls or files or tags):
            raise HTTPException(
                status_code=422,
                details="Either tags, files, or urls must be provided.",
            )

        if urls:
            if len(tags) != len(urls):
                raise HTTPException(
                    status_code=422,
                    detail=(
                        "When providing a list of urls,"
                        "a list ofcorresponding tags must also be provided."
                    ),
                )
            if len(file_types) != len(urls):
                raise HTTPException(
                    status_code=422,
                    detail=(
                        "When providing a list of urls, a list of"
                        "corresponding file_types must also be provided."
                    ),
                )
        elif files:
            if len(tags) != len(files):
                raise HTTPException(
                    status_code=422,
                    detail=(
                        "When providing a list of files,"
                        "a list of corresponding tags must also be provided."
                    ),
                )
            if len(file_types) != len(files):
                raise HTTPException(
                    status_code=422,
                    detail=(
                        "When providing a list of files, a list of"
                        "corresponding file_types must also be provided."
                    ),
                )

        if urls:
            file_items = self.receive_pdf_file_from_url(
                urls=urls,
                tags=tags,
                file_types=file_types,
            )
        elif files:
            files, filenames = zip(*map(self._unpack_file, files))
            file_items = self.receive_files_from_fp(
                files=files,
                filenames=filenames,
                tags=tags,
                file_types=file_types,
            )
        elif tags:
            file_items = self._chain_async(
                self.receive_files_from_tag(tag=tag) for tag in set(tags)
            )
        else:
            raise ValueError(
                "`files`, `urls`, and `tag` cannot be empty at the same time."
            )

        LOGGER.info(
            f"""Received files {[
                {
                    "name": file.name,
                    "tag": tag,
                    "type": file_type
                }
                for file, tag, file_type in zip(files, tags, file_types)
            ]} (chat_id = {chat_id})"""
        )

        collected_file_items = [file_item async for file_item in file_items]

        try:
            return await self.add_request(
                TaskType.ADD_USER_DOCS,
                session_id,
                (collected_file_items, chat_id),
            )
        except RecoverableException as ex:
            raise ex
        except Exception as e:
            raise RuntimeError(
                "An error occurred while adding the file to context. "
                "The file has not been added."
                f"More specifically: {e}"
            )

    @server_endpoints.register_method(
        "/refresh_user_docs", SESSION_APP, method="post"
    )
    async def refresh_user_docs(
        self, request: Request, docs: ManageUserDocs
    ) -> ResponseFileActions:
        """
        Endpoint refreshing documents in the context.

        Parameters
        ----------
        request : Request
            Object containing request metadata
        docs : ManageUserDocs
            IDs of documents to refresh

        Returns
        -------
        ResponseFileActions
            Response with information about refreshed files
        """
        session_id = request.cookies.get(SESSION_KEY)
        return await self.add_request(
            TaskType.REFRESH_USER_DOCS, session_id, docs
        )

    @server_endpoints.register_method(
        "/remove_user_docs", SESSION_APP, method="post"
    )
    async def remove_user_docs(
        self, request: Request, docs: ManageUserDocs
    ) -> ResponseFileActions:
        """
        Endpoint removing files from the server.

        Parameters
        ----------
        request : Request
            Object containing request metadata
        docs : ManageUserDocs
            IDs of documents to remove

        Returns
        -------
        ResponseFileActions
            Response with information about removed files
        """
        session_id = request.cookies.get(SESSION_KEY)
        return await self.add_request(
            TaskType.REMOVE_USER_DOCS, session_id, docs
        )

    @server_endpoints.register_method(
        "/export_chat_history",
        SESSION_APP,
        method="post",
    )
    async def export_chat_history(
        self,
        request: Request,
        body: ChatDescription,
    ):
        session_id = request.cookies.get(SESSION_KEY)
        return await self.add_request(
            TaskType.EXPORT_CHAT_HISTORY,
            session_id,
            body.id,
        )

    #########################
    # Manage chat documents #
    #########################

    @server_endpoints.register_method(
        "/add_chat_docs", SESSION_APP, method="post"
    )
    async def add_chat_docs(
        self, request: Request, docs: ManageChatDocs
    ) -> ResponseFileActions:
        """
        Endpoint adding loading documents to the chat.

        Parameters
        ----------
        request : Request
            Object containing request metadata
        docs : ManageChatDocs
            IDs of documents to add

        Returns
        -------
        ResponseFileActions
            Response with information about added files
        """
        session_id = request.cookies.get(SESSION_KEY)
        return await self.add_request(TaskType.ADD_CHAT_DOCS, session_id, docs)

    @server_endpoints.register_method(
        "/remove_chat_docs", SESSION_APP, method="post"
    )
    async def remove_chat_docs(
        self, request: Request, docs: ManageChatDocs
    ) -> ResponseFileActions:
        """
        Endpoint removing documents from the chat.

        Parameters
        ----------
        request : Request
            Object containing request metadata
        docs : ManageChatDocs
            IDs of documents to remove

        Returns
        -------
        ResponseFileActions
            Response with information about removed files
        """
        session_id = request.cookies.get(SESSION_KEY)
        return await self.add_request(
            TaskType.REMOVE_CHAT_DOCS, session_id, docs
        )

    @server_endpoints.register_method(
        "/remove_chat_document_by_tag", SESSION_APP, method="post"
    )
    async def remove_chat_document_by_tag(
        self, request: Request, body: ManageChatTag
    ) -> ResponseFileActions:
        """
        Endpoint removing a document from the chat based on the shared tag.

        Parameters
        ----------
        request : Request
            Object containing request metadata
        body : ManageChatTag
            Shared tags of documents to remove

        Returns
        -------
        ResponseFileActions
            Response with information about removed files
        """
        session_id = request.cookies.get(SESSION_KEY)
        return await self.add_request(
            TaskType.REMOVE_CHAT_DOCUMENT_BY_TAG, session_id, body
        )

    @server_endpoints.register_method(
        "/load_chat_docs", SESSION_APP, method="post"
    )
    async def load_chat_docs(
        self, request: Request, docs: ManageChatDocs
    ) -> ResponseFileActions:
        """
        Endpoint loading documents to the context.

        Parameters
        ----------
        request : Request
            Object containing request metadata
        docs : ManageChatDocs
            IDs of documents to load

        Returns
        -------
        ResponseFileActions
            Response with information about loaded files
        """
        session_id = request.cookies.get(SESSION_KEY)
        return await self.add_request(
            TaskType.LOAD_CHAT_DOCS, session_id, docs
        )

    @server_endpoints.register_method(
        "/unload_chat_docs", SESSION_APP, method="post"
    )
    async def unload_chat_docs(
        self, request: Request, docs: ManageChatDocs
    ) -> ResponseFileActions:
        """
        Endpoint unloading documents from the context.

        Parameters
        ----------
        request : Request
            Object containing request metadata
        docs : ManageChatDocs
            IDs of documents to unload

        Returns
        -------
        ResponseFileActions
            Response with information about unloaded files
        """
        session_id = request.cookies.get(SESSION_KEY)
        return await self.add_request(
            TaskType.UNLOAD_CHAT_DOCS, session_id, docs
        )

    @server_endpoints.register_method(
        "/files_info", SESSION_APP, method="post"
    )
    async def send_files_info(
        self, request: Request, body: ChatDescription
    ) -> list[ResponseChatDocumentInfo]:
        """
        Endpoint sending information about files associated with the chat.

        Parameters
        ----------
        request : Request
            Object containing request metadata
        body : ChatDescription
            Chat ID

        Returns
        -------
        list[ResponseChatDocumentInfo]
            Response with information about chat documents
        """
        session_id = request.cookies.get(SESSION_KEY)
        return await self.add_request(
            TaskType.CHAT_DOCUMENTS_INFO, session_id, body.id
        )

    @server_endpoints.register_method("/get_document_file", SESSION_APP)
    async def get_document_file(
        self, request: Request, chat_id: ChatId, document_id: DocId
    ) -> FileResponse:
        """
        Endpoint returning the original file of a document associated
        with the chat, so the client can present it (e.g. render PDF
        page previews for documents that are not hosted online).

        Parameters
        ----------
        request : Request
            Object containing request metadata
        chat_id : ChatId
            ID of the chat the document belongs to
        document_id : DocId
            ID of the document

        Returns
        -------
        FileResponse
            Response with the original file of the document

        Raises
        ------
        HTTPException
            Raised when the stored file cannot be found on the server
        """
        session_id = request.cookies.get(SESSION_KEY)
        file_info = await self.add_request(
            TaskType.GET_DOCUMENT_FILE, session_id, (chat_id, document_id)
        )

        if not Path(file_info.path).is_file():
            raise HTTPException(
                status_code=Status.HTTP_404_NOT_FOUND,
                detail="Requested document does not exist on the server",
            )

        media_type, _ = mimetypes.guess_type(file_info.name)
        return FileResponse(
            path=file_info.path,
            media_type=media_type or "application/octet-stream",
            filename=file_info.name,
            content_disposition_type="inline",
        )

    @server_endpoints.register_method("/type_options", DEFAULT_APP)
    def send_type_options(self) -> ResponseTypeOptions:
        """
        Endpoint sending information about supported types.

        Returns
        -------
        ResponseTypeOptions
            Response with a list of supported types.
        """
        options = list(Parser.list_types())
        options.append("png")
        LOGGER.info(f"Requested type options: {options}")
        return ResponseTypeOptions(
            type=SystemMessageType.INFO,
            message="",
            options=options,
            default=Parser.get_default(self.config),
            file_extension_mapping=Parser.get_extension_mapping(
                self.config, single=True
            ),
        )

    @server_endpoints.register_method(
        "/tag_options", SESSION_APP, method="post"
    )
    async def send_tag_options(
        self, request: Request, body: ChatDescription
    ) -> ResponseOptions:
        """
        Endpoint sending information about used tags by the client.

        Parameters
        ----------
        request : Request
            Object containing request metadata
        body : ChatDescription
            Chat ID

        Returns
        -------
        ResponseOptions
            Response with a list of used tags
        """
        session_id = request.cookies.get(SESSION_KEY)
        return await self.add_request(
            TaskType.TAG_OPTIONS, session_id, body.id
        )

    @server_endpoints.register_method("/models", DEFAULT_APP)
    async def get_models(self, request: Request) -> JSONResponse:
        """
        Gets a list of available models.

        Parameters
        ----------
        request : Request
            Object containing request metadata

        Returns
        -------
        JSONResponse
            Response with a list of models.
        """
        models = await self.add_request(TaskType.MODEL_LIST, None, None)
        return JSONResponse(models)

    @server_endpoints.register_method("/document_exists", DEFAULT_APP)
    async def document_exists(
        self, request: Request, tag: str
    ) -> JSONResponse:
        """
        Verifies whether a given component exists in the database.

        Parameters
        ----------
        request : Request
            Object containing request metadata
        tag : str
            Name of the component to verify

        Returns
        -------
        JSONResponse
            Response with boolean flag indicating existence of the tag
        """
        return JSONResponse({"exists": tag in self.components})

    @server_endpoints.register_method("/components", DEFAULT_APP)
    async def get_components(self, request: Request) -> JSONResponse:
        """
        Fetches all components present in the database.

        Parameters
        ----------
        request : Request
            Object containing request metadata

        Returns
        -------
        JSONResponse
            Response with a list of components.
        """
        return JSONResponse([c.model_dump() for c in self.components])

    @server_endpoints.register_method("/request_file/{path:path}", DEFAULT_APP)
    async def show_file(self, path: str) -> FileResponse:
        """
        Endpoint displaying a file from the database in the browser.

        Parameters
        ----------
        path : str
            Path to the file on the server.

        Returns
        -------
        FileResponse
            Requested file
        """
        LOGGER.info(f"Requested to view file: {path}")
        if not os.path.exists(path):
            LOGGER.exception("Requested file does not exist.")
        return FileResponse(path)

    def _register_session(
        self, session_id: str | None = None
    ) -> tuple[str, dict, str, datetime]:
        """
        Wrapper function to register a new session or update if
        it already exists.

        The function provides all the required parameters for
        invocation `self.sessions.add_session`. However,
        direct calls to the underlying function are still
        possible. It is a helper to avoid code duplication.

        Parameters
        ----------
        session_id : str | None, optional
            ID of a session to be registered or None if this ID should
            be generated automatically, by default None.

        Returns
        -------
        tuple[str, dict, str, datetime]
            Returns a quartet of values: `session_id`, `token`,
            `refresh_token`, and `expires`.
        """
        now = datetime.now(tz=timezone.utc)
        session_id = session_id if session_id else str(uuid4())
        expires = now + timedelta(minutes=SESSION_EXPIRE_MINUTES)
        token = {
            "id": session_id,
            "max_age": ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        }
        refresh_token = {"id": str(uuid4())}
        self.sessions.add_session(session_id, token, refresh_token, expires)

        return (session_id, token, refresh_token, expires)

    def setup_new_tokens(
        self, session_id: str | None = None
    ) -> EncodedTokenItem:
        """
        Creates JWT token and refresh token.

        Parameters
        ----------
        session_id : str | None
            ID of the session - if None, it will be generated as UUID

        Returns
        -------
        EncodedTokenItem
            Object containing generated tokens
        """
        import jwt

        session_id, token, refresh_token, _ = self._register_session(
            session_id
        )
        enc_token = jwt.encode(token, JWT_SECRET, ALGORITHM)
        enc_refresh_token = jwt.encode(refresh_token, JWT_SECRET, ALGORITHM)

        return EncodedTokenItem(
            id=token["id"],
            token_age=ACCESS_TOKEN_EXPIRE_MINUTES * 60,
            session_age=SESSION_EXPIRE_MINUTES * 60,
            encoded_token=enc_token,
            encoded_refresh_token=enc_refresh_token,
        )

    def attach_tokens(self, token_item: EncodedTokenItem, response: Response):
        """
        Adds JWT token and refresh token to the response cookies.

        Parameters
        ----------
        token_item : EncodedTokenItem
            Object containing generated tokens
        response : Response
            Object containing response metadata
        """
        response.set_cookie(
            SESSION_KEY,
            token_item.id,
            max_age=token_item.session_age,
            httponly=False,
            secure=self.https,
        )
        response.set_cookie(
            TOKEN_KEY,
            token_item.encoded_token,
            max_age=token_item.token_age,
            httponly=True,
            secure=self.https,
        )
        response.set_cookie(
            REFRESH_KEY,
            token_item.encoded_refresh_token,
            max_age=token_item.session_age,
            httponly=True,
            secure=self.https,
        )

    @staticmethod
    def stop():
        """Terminates the server forcefully."""
        os.kill(os.getpid(), signal.SIGTERM)

    def _stop_if_exception_or_cancelled(self, future: asyncio.Future) -> None:
        """
        Stops the server if a given future holds exception.

        Usually used in `asyncio.add_done_callback` if there is no way to
        recover.

        Parameters
        ----------
        future : asyncio.Future
            Future to be verified

        Returns
        -------
        None
        """
        if future in self.background_tasks:
            self.background_tasks.remove(future)
        if getattr(self, "_shutting_down", False):
            return
        if future.cancelled():
            self.stop()
        elif ex := future.exception():
            LOGGER.exception(ex)
            self.stop()

    async def cleanup_sessions(self):
        """
        Cleans the resources of expired sessions.
        """
        old_sessions = await self.sessions.cleanup_expired_sessions()
        if old_sessions:
            task = self.add_request_sync(TaskType.CLEANUP, None, old_sessions)
            await task

    async def cleanup_background_tasks(self, cancel: bool = False):
        """
        Removes started background tasks.

        Parameters
        ----------
        cancel : bool
            If true, tasks that haven't been completed yet are cancelled.
        """
        done = []
        for task in list(self.background_tasks):
            if task.cancelled():
                self.background_tasks.remove(task)
            elif task.done():
                done.append(task)
                self.background_tasks.remove(task)
            elif cancel:
                task.cancel()
                self.background_tasks.remove(task)

        if done:
            await asyncio.gather(*done)
            LOGGER.debug(f"Cleaned background tasks: {done}")

    def create_background_task(
        self,
        awaitable: asyncio.Future[Any] | Coroutine,
        name: str | None = None,
    ):
        """
        Creates asynchronous task in the background.

        Parameters
        ----------
        awaitable : asyncio.Future[Any] | Coroutine
            Awaitable object to be run
        name : str | None
            Name of the task
        """
        if isinstance(awaitable, Coroutine):
            task = asyncio.create_task(awaitable, name=name)
        else:
            task = awaitable
        task.add_done_callback(self._stop_if_exception_or_cancelled)
        self.background_tasks.add(task)

    def create_periodic_task(
        self, func: Callable[[], Awaitable[Any]], interval: float
    ):
        """
        Creates recursive background task.

        Parameters
        ----------
        func : Callable[[], Awaitable[Any]]
            Asynchronous function for task creation
        interval : float
            Amount of seconds between task repetition
        """

        async def wrapper():
            await func()
            await asyncio.sleep(interval)
            self.create_background_task(wrapper(), func.__name__)

        self.create_background_task(wrapper(), func.__name__)

    @asynccontextmanager
    async def lifespan(self, app: FastAPI) -> AsyncGenerator[None, None]:
        """
        Context manager setting up environment for server
        and cleaning it on exit.

        Parameters
        ----------
        app : FastAPI
            Instance of the server

        Yields
        ------
        None
        """
        self._shutting_down = False
        run_background_communication()
        self._stream_distributor_task = self.create_background_task(
            self._stream_distributor()
        )
        self.create_background_task(self.emit_status_updates())
        self.create_periodic_task(
            self.cleanup_sessions, SESSION_EXPIRE_MINUTES * 60 // 2
        )
        self.create_periodic_task(
            self.cleanup_background_tasks,
            BACKGROUND_TASKS_CLEANUP_MINUTES * 60,
        )
        self.create_background_task(self.setup_model())

        try:
            yield
        except asyncio.exceptions.CancelledError:
            pass
        finally:
            self._shutting_down = True
            if self._stream_distributor_task is not None:
                self._stream_distributor_task.cancel()
                try:
                    await self._stream_distributor_task
                except (asyncio.CancelledError, EOFError, OSError):
                    pass
            try:
                await self._unblock_stream_queues()
            except (asyncio.CancelledError, EOFError, OSError):
                pass
            try:
                await self.cleanup_background_tasks(cancel=True)
            except (asyncio.CancelledError, EOFError, OSError):
                pass
            stop_all()

    async def catch_exceptions(
        self, request: Request, call_next: Callable
    ) -> Response:
        """
        Middleware, caching raised exceptions.

        Parameters
        ----------
        request : Request
            Object containing request metadata
        call_next : Callable
            Next middleware function

        Returns
        -------
        Response
            Response to the request
        """
        try:
            return await call_next(request)
        except RecoverableException as ex:
            handler = ExceptionHandler.dispatch(ex.args[0])

            # Start async task with error handling
            self.create_background_task(
                handler.backend_handle(ex, self.sessions, LOGGER)
            )

            # Notify the user
            return JSONResponse(
                ResponseItem(
                    type=SystemMessageType.WARNING,
                    message=handler.message(),
                ).model_dump(),
                status_code=200,
            )
        except FatalException as ex:
            LOGGER.error(f"Fatal exception: {ex}")
            self.stop()
        except Exception as ex:
            trace = "\n".join(traceback.format_tb(ex.__traceback__))

            # Send full stack trace to session
            session_id = request.cookies.get(SESSION_KEY)
            await self.add_request(
                TaskType.EXCEPTION, session_id, [str(ex), trace]
            )

            # Log full stack trace
            error_msg = f"Exception: {ex}\nStack trace:\n{trace}"
            LOGGER.error(error_msg)

            if type(ex).__name__ in [
                "Timeout",
                "ReadTimeout",
                "ConnectTimeout",
            ]:
                chat_msg = f"Could not download file from {ex.request.url} - connection timed out"  # noqa: E501
            elif type(ex).__name__ in [
                "HTTPError",
                "ConnectionError",
                "SSLError",
                "ProxyError",
            ]:
                chat_msg = f"Could not download file from {ex.request.url} - a connection error occurred"  # noqa: E501
            elif type(ex).__name__ == "SharedTagNotFound":
                chat_msg = "File upload failed \n\n The requested shared tag does not exist"  # noqa: E501
            elif type(ex).__name__ == "FileNotFoundError":
                chat_msg = (
                    "File upload failed \n\n The requested file does not exist"
                )
            elif type(ex).__name__ == "OutOfMemoryError":
                chat_msg = "File upload failed \n\n The GPU ran out of memory"
            else:
                chat_msg = (
                    f"Exception type: {type(ex).__name__}\n\n" f"{str(ex)}"
                )

            return JSONResponse(
                ResponseItem(
                    type=SystemMessageType.ERROR,
                    message=chat_msg,
                ).model_dump(),
                status_code=500,
            )

    async def validate_session(
        self, request: Request, call_next: Callable
    ) -> Response:
        """
        Middleware, checking if session is active.

        Parameters
        ----------
        request : Request
            Object containing request metadata
        call_next : Callable
            Next middleware function

        Returns
        -------
        Response
            Response to the request

        Raises
        ------
        Exception
            Exception raised during request processing
        """
        new_token = None

        # Try to validate existing session
        valid_session, refresh, session_id = self.sessions.validate_session(
            request
        )

        # Try to refresh session
        if not valid_session or refresh:
            (
                valid_refresh_token,
                _,
                session_id,
            ) = self.sessions.validate_refresh_session(request)
            if not valid_refresh_token:
                return JSONResponse(
                    ResponseItem(
                        type=SystemMessageType.ERROR,
                        message=(
                            "Your session expired. Please refresh the page"
                            + " to create a new session."
                        ),
                    ).model_dump(),
                    status_code=401,
                )
            new_token = self.setup_new_tokens(session_id)

        try:
            response = await call_next(request)
            if new_token:
                self.attach_tokens(new_token, response)
            return response
        except asyncio.CancelledError:
            return JSONResponse(
                ResponseItem(
                    type=SystemMessageType.ERROR,
                    message="The server is no longer available",
                ).model_dump(),
                status_code=503,
            )
        except Exception as ex:
            # Restore default session status
            self.sessions.update_status(session_id)
            raise ex

    def register_endpoints(
        self,
        endpoints: Endpoints,
        name_to_app: dict[str, FastAPI] | None = None,
    ):
        """
        Registers all defined endpoints.

        Parameters
        ----------
        endpoints : Endpoints
            Object with defined endpoints
        name_to_app : dict[str, FastAPI] | None
            Dictionary mapping the name to the app, by default
            maps empty string to the self
        """
        if name_to_app is None:
            name_to_app = {self.DEFAULT_APP: self}
        for (name, endpoint), (method, func) in endpoints.endpoints.items():
            assert (
                name in name_to_app
            ), f"Cannot register method for app with name: {name}"
            LOGGER.debug(f"{name}{endpoint} ({method}): {func}")
            getattr(name_to_app[name], method)(endpoint)(getattr(self, func))
