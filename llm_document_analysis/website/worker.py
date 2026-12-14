# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with worker process and mechanisms for server-worker communication.
"""
import asyncio
import inspect
import json
import logging
import pickle
import sys
from asyncio import Future, get_event_loop
from datetime import datetime
from enum import Enum, auto
from itertools import chain
from pathlib import Path
from queue import Empty
from threading import Thread
from time import sleep, time
from typing import (
    Any,
    AsyncIterator,
    Awaitable,
    Callable,
    Dict,
    Iterable,
    Optional,
    Self,
    Tuple,
    TypeVar,
)
from uuid import uuid4

from torch.multiprocessing import Manager, Pipe, Queue

from llm_document_analysis.chat.llms.base import ChatModel
from llm_document_analysis.chat.llms.model_registry import get_model
from llm_document_analysis.config import Config
from llm_document_analysis.extract.formats import ParserException
from llm_document_analysis.retrieval.storage.entry import (
    ChatId,
    DocId,
    UserId,
)
from llm_document_analysis.retrieval.storage.exception import (
    ChatDocumentAlreadyExistsError,
    ChatDocumentNotFoundError,
    DocumentAlreadyExistsError,
    DocumentAlreadyInContextError,
    DocumentAlreadyNotInContextError,
    DocumentNotFoundError,
)
from llm_document_analysis.server.manager import SessionManager
from llm_document_analysis.utils.global_types import SourceTypes
from llm_document_analysis.website.message_types import (
    Capabilities,
    ChatContent,
    ChatData,
    ChatDescription,
    ChatList,
    ClientStatusCode,
    Component,
    ComponentOptions,
    FileAction,
    FileActionCode,
    ManageChatDocs,
    ManageChatTag,
    ManageUserDocs,
    NewFileDescription,
    ResponseChatDocumentInfo,
    ResponseDocumentFile,
    ResponseFileActions,
    ResponseHistoryEntry,
    ResponseItem,
    ResponseOptions,
    SystemMessageType,
)
from llm_document_analysis.website.sessions import Sessions

# Process that executes tasks one by one in a queue
WORKER_PROC = None

# Queue for putting tasks from the main to a worker process
SUBPROC_INPUT_Q = None

# Queue for retrieving the results from the worker process
SUBPROC_OUTPUT_Q = None

# Thread for settings results of the futures
BACKGROUND_TH = None
THREAD_RUNNING = True

# UUID-Future mapping for async task completion handling
FUTURE_RESULTS: Dict[str, Future] = {}

# Dictionary for having a shared str between the main process and the worker
mp_manager = Manager()
SHARED_DICT = mp_manager.dict()

# UUID of the task that is currently being executed by the worker process
SHARED_DICT["current_uuid"] = ""

# Pipe for passing the streamed LLM response between processes
read_stream_conn = None
write_conn = None

# Amount of seconds between two server errors for the latter to be
# handled. If time does not exceed the given interval, the server
# stops
ERROR_COOLDOWN = None

# Chat session manager
manager = SessionManager()


def get_subproc_input_q():
    """Initializes and returns SUBPROC_INPUT_Q."""
    from torch.multiprocessing import Queue

    global SUBPROC_INPUT_Q
    if SUBPROC_INPUT_Q is None:
        SUBPROC_INPUT_Q = Queue()

    return SUBPROC_INPUT_Q


class TaskType(Enum):
    """
    Type of the worker tasks.
    """

    # Generate response to the prompt
    PROMPT = auto()
    # Generate response stream
    STREAMING = auto()
    # Check model capabilities
    CHECK_CAPABILITIES = auto()
    # Cleanup expired sessions
    CLEANUP = auto()
    # Set up session manager
    SETUP = auto()
    # Set up new session
    NEW_SESSION = auto()
    # Get list of chats
    CHAT_LIST = auto()
    # Get list of models
    MODEL_LIST = auto()

    ########
    # Chat #
    ########
    # Set up new chat
    NEW_CHAT = auto()
    # Remove chat
    REMOVE_CHAT = auto()
    # Request information about files
    CHAT_DOCUMENTS_INFO = auto()
    # Request provided tags
    TAG_OPTIONS = auto()
    # Save chat with user feedback
    SAVE_FEEDBACK = auto()
    # Request information about a chat
    CHAT_CONTENT = auto()
    # Request the original file of a chat document
    GET_DOCUMENT_FILE = auto()
    # Switch model
    SWITCH_MODEL = auto()
    # Export chat history
    EXPORT_CHAT_HISTORY = auto()

    #########################
    # Manage chat documents #
    #########################
    # Add documents
    ADD_CHAT_DOCS = auto()
    # Load documents
    LOAD_CHAT_DOCS = auto()
    # Unload documents
    UNLOAD_CHAT_DOCS = auto()
    # Remove files
    REMOVE_CHAT_DOCS = auto()
    # Remove files
    REMOVE_CHAT_DOCUMENT_BY_TAG = auto()
    # Add local documents
    ADD_LOCAL_DOCS = auto()

    ################
    # Manage user #
    ################
    # Add component
    ADD_COMPONENT = auto()
    # Remove component
    REMOVE_COMPONENT = auto()
    # Add documents
    ADD_USER_DOCS = auto()
    # Refresh files
    REFRESH_USER_DOCS = auto()
    # Remove files
    REMOVE_USER_DOCS = auto()

    # Send exception trace
    EXCEPTION = auto()
    # Reload the model
    RELOAD = auto()


WorkerFuncArgs = (
    list[str]
    | ChatId
    | tuple[list[DocId], ChatId]
    | tuple[list[NewFileDescription], ChatId | None]
    | tuple[str, Config]
    | tuple[ChatId, list[str]]
    | tuple[ChatId, DocId]
    | tuple[str, ChatId | None]
    | tuple[str, ChatId]
    | (str | None)
    | ManageChatDocs
    | ManageUserDocs
    | ManageChatTag
    | Exception
    | None
)
WorkerFunc = Callable[
    [str | None, WorkerFuncArgs, logging.Logger], ResponseItem | None
]
MAP_TYPE_FUNCTION: dict[TaskType, WorkerFunc] = {}

# Single document
ManageChatDocArgs = tuple[DocId, ChatId]
ManageUserDocArgs = DocId

# Multiple documents
ManageChatDocsArgs = ManageChatDocs
ManageUserDocsArgs = ManageUserDocs

# Manage tasks
T = TypeVar("T", bound=(ManageChatDocArgs | ManageUserDocArgs))
ManageDocTask = Callable[
    [str, T, logging.Logger], FileActionCode | Awaitable[FileActionCode]
]
T_b = TypeVar("T_b", bound=(ManageChatDocsArgs | ManageUserDocsArgs))
ManageDocsTask = Callable[
    [str, T_b, logging.Logger],
    ResponseFileActions | Awaitable[ResponseFileActions],
]


class RecoverableException(Exception):
    """Exception indicating theat the server is trying to recover."""

    ...


class FatalException(Exception):
    """Exception that can't be resolved by a server."""

    ...


class ExceptionHandler:
    """Exception handler for critical server errors."""

    _handlers: list[type[Self]] = []
    _last_failure = None

    def __init_subclass__(cls):
        """Regiesters handlers."""
        super().__init_subclass__()
        cls._handlers.append(cls)

    @classmethod
    def dispatch(cls, ex: Exception) -> type[Self] | None:
        """
        Returns first exception handler that supports the given exception.

        Parameters
        ----------
        ex : Exception
            Exception to handle

        Returns
        -------
        type[Self] | None
            Handler that supports exception. Returned if none of the handlers
            support the given exception
        """
        if isinstance(ex, RecoverableException):
            ex = ex.args[0]
        for handler in cls._handlers:
            if handler.supports(ex):
                return handler

    @classmethod
    def supports(cls, ex: Exception) -> bool:
        """
        Verifies whether the given exception is supported.

        Parameters
        ----------
        ex : Exception
            Exception to verify

        Returns
        -------
        bool
            True if the exception is supported

        """
        ...

    @classmethod
    def fallback(cls) -> TaskType:
        """
        Type of the worker task that would be used as a fallback.

        Returns
        -------
        TaskType
            Type of the task
        """
        ...

    @classmethod
    def client_status_code(cls) -> ClientStatusCode | None:
        """
        Status code for broadcasting changed status.

        Returns
        -------
        ClientStatusCode | None
            Status code to broadcast
        """
        ...

    @classmethod
    def message(cls) -> str:
        """
        Message to be sent to the clients which wait in the queue.

        Returns
        -------
        str
            Content of the message
        """
        ...

    @classmethod
    def worker_handle(cls, ex: Exception, logger: logging.Logger):
        """
        Function to be called right after the worker encounters supported
        exception.

        Parameters
        ----------
        ex : Exception
            Exception to be handled
        logger : logging.Logger
            Object creating logs
        """
        ...

    @classmethod
    async def backend_handle(
        cls,
        ex: RecoverableException,
        sessions: Sessions,
        logger: logging.Logger,
    ):
        """
        Function to be called after the backend receives the exception from
        the worker.

        Broadcasts status, if defined, and requests fallback worker task.

        Parameters
        ----------
        ex : RecoverableException
            Exception to handle
        sessions : Sessions
            Sessions for status updates
        logger : logging.Logger
            Object creating logs

        Raises
        ------
        FatalException
            Raised when error happened too soon after the previous one
            or when the error occurs during the recovery
        """
        if cls._last_failure:
            if time() - cls._last_failure < ERROR_COOLDOWN:
                raise FatalException(
                    "Unacceptable time interval between fatal "
                    f"errors: {ex}.\nLast error: "
                    f"{datetime.fromtimestamp(cls._last_failure)}"
                )
        cls._last_failure = time()

        if code := cls.client_status_code():
            sessions.set_default_status(code)
            sessions.broadcast()

        logger.warn(f"Encountered error {ex}, retrying")

        try:
            await add_request(cls.fallback(), None, None)[0]
        except Exception as ex:
            raise FatalException(f"Couldn't recover after fatal error: {ex}")

        if code := cls.client_status_code():
            sessions.set_default_status(ClientStatusCode.CONNECTED)
            sessions.broadcast(predicate=lambda x: x.status == code)


class OOMHandler(ExceptionHandler):
    """Handler for OutOfMemory exceptions."""

    @classmethod
    def supports(cls, ex: Exception):
        return type(ex).__name__ == "OutOfMemoryError"

    @classmethod
    def worker_handle(cls, ex: Exception, logger: logging.Logger):
        logger.warn(f"Clearing queue with exception: {ex}")
        clear_queue(ex)
        logger.warn("Cleared the input queue.")

    @classmethod
    def message(cls) -> str:
        return (
            "Something went wrong, the model is being reloaded. "
            "Please, try again."
        )

    @classmethod
    def fallback(cls) -> TaskType:
        return TaskType.RELOAD

    @classmethod
    def client_status_code(cls):
        return ClientStatusCode.RELOADING


def worker_task(type_: TaskType) -> Callable:
    """
    Decorator associating function with TaskType.

    Cannot be used twice for the same TaskType.

    Parameters
    ----------
    type_ : TaskType
        Task type to register the function.

    Returns
    -------
    Callable
        Decorator function
    """

    def _decorator(func: WorkerFunc):
        assert (
            type_ not in MAP_TYPE_FUNCTION
        ), "Cannot register more than one function per task type"
        MAP_TYPE_FUNCTION[type_] = func
        return func

    return _decorator


@worker_task(TaskType.NEW_SESSION)
def register_new_session(
    session_id: str, user_id: str, logger: logging.Logger
):
    """
    Registers a client session.

    Parameters
    ----------
    session_id : str
        ID of the session
    user_id : str
        ID of the user
    logger : logging.Logger
        Object creating logs
    """
    manager.new_session(
        id=session_id,
        user_id=user_id,
    )


@worker_task(TaskType.NEW_CHAT)
def new_chat(
    session_id: str, _content: Any, logger: logging.Logger
) -> ChatDescription:
    """
    Creates a chat.

    Parameters
    ----------
    session_id : str
        ID of the session
    _content : Any
        Redundant parameter to match required signature
    logger : logging.Logger
        Object creating logs

    Returns
    -------
    ChatDescription
        Description of a newly added chat
    """
    logger.debug(f"{session_id}: Creating new chat")
    return ChatDescription(
        type=SystemMessageType.INFO,
        message="",
        id=manager.new_chat(session_id).id,
    )


@worker_task(TaskType.REMOVE_CHAT)
def remove_chat(session_id: str, chat_id: ChatId, logger: logging.Logger):
    """
    Removes the chat.

    Parameters
    ----------
    session_id : str
        ID of the session
    chat_id : ChatId
        ID of the chat to remove
    logger : logging.Logger
        Object creating logs
    """
    logger.debug(f'{session_id}: Leaving "{chat_id}" chat')
    manager.remove_chat(session_id, chat_id)


@worker_task(TaskType.PROMPT)
async def generate_prompt(
    session_id: str, content: tuple[ChatId, list[str]], logger: logging.Logger
) -> ResponseHistoryEntry:
    """
    Generates response to the prompt.

    Parameters
    ----------
    session_id : str
        ID of the session
    content: tuple[ChatId, list[str]]
        Prompt and ID of the chat to which the response should be added
    logger : logging.Logger
        Object creating logs

    Returns
    -------
    ResponseHistoryEntry
        Generated history entry
    """
    from rich.console import Console

    prompt_str = " ".join(content[1])
    logger.debug(f"Processing prompt: {prompt_str}")

    console = Console()
    with console.status("Generating response\n"):
        history_entry = await manager.request(
            session_id, content[0], prompt_str
        )

    return ResponseHistoryEntry.from_history_entry(
        message=history_entry.format_str(),
        history_entry=history_entry,
        get_components=lambda doc_id: manager.get_document_components(
            session_id, doc_id
        ),
    )


@worker_task(TaskType.STREAMING)
async def stream_response(
    session_id: str, content: tuple[ChatId, list[str]], logger: logging.Logger
):
    """
    Generates a streaming response to the prompt.

    Parameters
    ----------
    session_id : str
        ID of the session
    content: tuple[ChatId, list[str]]
        Prompt and ID of the chat to which the response should be added
    logger : logging.Logger
        Object creating logs
    """
    chat_id = content[0]
    prompt_str = " ".join(content[1])
    logger.debug(f"Processing prompt: {prompt_str}")

    response = await manager.request(
        session_id, content[0], prompt_str, stream=True
    )

    if isinstance(response, AsyncIterator):
        async for chunk in response:
            text = None
            if isinstance(chunk, dict):
                if "choices" in chunk:
                    # llama.cpp streaming format
                    if "content" in chunk["choices"][0]["delta"]:
                        text = chunk["choices"][0]["delta"]["content"]
                else:
                    # list of paragraphs
                    _stream_item(session_id, chat_id, "sources", chunk)
                    break
            else:
                # OpenAI API streaming format
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                text = choice.delta.content
                if text:
                    _stream_item(session_id, chat_id, "text", text)
                # Do not stop on finish_reason: the wrapped generator still
                # has to run its post-stream logic (history save + yielding
                # references) which happens after the upstream ends.
                continue
            if text:
                _stream_item(session_id, chat_id, "text", text)
    else:
        _stream_item(session_id, chat_id, "text", response.format_str())

    _stream_item(session_id, chat_id, "stop", None)


def _stream_item(session_id: str, chat_id: ChatId, msg_type: str, payload):
    try:
        write_conn.send(
            {
                "session_id": session_id,
                "chat_id": chat_id,
                "content": json.dumps({"type": msg_type, "data": payload}),
            }
        )

    except (BrokenPipeError, OSError):
        pass


@worker_task(TaskType.CHAT_LIST)
def get_chat_list(
    session_id: str, user_id: UserId, logger: logging.Logger
) -> ChatList:
    """
    Gets a list of chats owned by the user.

    Parameters
    ----------
    session_id : str
        ID of the session
    user_id : UserId
        User ID
    logger : logging.Logger
        Object creating logs

    Returns
    -------
    ChatList
        Response with a list of user chats
    """
    chats = manager.get_user_chats(session_id)
    return ChatList(
        data=[
            ChatData(id=chat.uuid, name=chat.name, timestamp=chat.timestamp)
            for chat in chats
        ]
    )


@worker_task(TaskType.CHECK_CAPABILITIES)
def check_capabilities(
    session_id: str, chat_id: ChatId, logger: logging.Logger
) -> Capabilities:
    """
    Checks the capabilities of the loaded model.

    Parameters
    ----------
    session_id : str
        ID of the session
    chat_id: ChatId
        Chat ID
    logger : logging.Logger
        Object creating logs

    Returns
    -------
    Capabilities
        Capabilities of the currently loaded model
    """
    return manager.check_capabilities(session_id, chat_id)


@worker_task(TaskType.SWITCH_MODEL)
def switch_model(
    session_id: str,
    content: tuple[str, ChatId | None],
    logger: logging.Logger,
) -> None:
    """
    Switches the model used to generate responses.
    Only available for OpenAI API LLMs.

    Parameters
    ----------
    session_id : str
        ID of the session
    content : tuple[str, ChatId | None]
        Name of the model and chat ID
    logger : logging.Logger
        Object creating logs
    """
    manager.switch_model(session_id, content[1], content[0])


@worker_task(TaskType.MODEL_LIST)
async def get_models(
    _session_id: None,
    _content: None,
    logger: logging.Logger,
) -> list[str]:
    """
    Gets a list of available models.

    Parameters
    ----------
    _session_id : None
        ID of the session
    _content : None
        Placeholder to match required signature
    logger : logging.Logger
        Object creating logs

    Returns
    -------
    list[str]
        List of models
    """
    return await manager.get_models()


@worker_task(TaskType.SAVE_FEEDBACK)
def save_feedback(
    session_id: str, content: tuple[ChatId, bool], logger: logging.Logger
) -> None:
    """
    Saves chat with user feedback.

    Parameters
    ----------
    session_id : str
        ID of the session
    content: tuple[ChatId, bool]
        ID of the chat to save and user opinion on the quality of the chat
    logger : logging.Logger
        Object creating logs
    """
    manager.save_chat_feedback(session_id, content[0], content[1])


@worker_task(TaskType.EXPORT_CHAT_HISTORY)
def export_chat_history(
    session_id: str,
    content: ChatId,
    logger: logging.Logger,
) -> Any:
    """
    Exports chat history.

    Parameters
    ----------
    session_id : str
        Session ID
    content : ChatId
        Chat ID
    logger : logging.Logger
        Object creating logs

    Returns
    -------
    Any
        Exported chat history
    """
    chat_id = content
    return manager.export_chat_history(session_id, chat_id)


def manage_chat_task(
    log_prefix: str
) -> Callable[
    [ManageDocTask[ManageChatDocArgs]], ManageDocsTask[ManageChatDocsArgs]
]:
    """
    Creates task for managing multiple chat documents from a function that
    handles a single chat document.

    Parameters
    ----------
    log_prefix : str
        Name of the task in logs

    Returns
    -------
    Callable[[ManageDocTask[ManageChatDocArgs]], ManageDocsTask[ManageChatDocsArgs]]
        Wrapper function for a task
    """  # noqa: E501

    def transform(arg: ManageChatDocsArgs) -> Iterable[ManageChatDocArgs]:
        return [(id, arg.chat_id) for id in arg.document_ids]

    return _manage_task("Chat " + log_prefix, transform=transform)


def manage_user_task(
    log_prefix: str
) -> Callable[
    [ManageDocTask[ManageUserDocArgs]], ManageDocsTask[ManageUserDocsArgs]
]:
    """
    Creates task for managing multiple user documents from a function that
    handles a single user document.

    Parameters
    ----------
    log_prefix : str
        Name of the task in logs

    Returns
    -------
    Callable[[ManageDocTask[ManageUserDocArgs]], ManageDocsTask[ManageUserDocsArgs]]
        Wrapper function for a task
    """  # noqa: E501

    def transform(arg: ManageUserDocsArgs) -> Iterable[ManageUserDocArgs]:
        return arg.document_ids

    return _manage_task("User " + log_prefix, transform=transform)


def _manage_task(
    log_prefix: str, transform: Callable[[T_b], Iterable[T]]
) -> Callable[[ManageDocTask[T]], ManageDocsTask[T_b]]:
    """
    Decorator for managing tasks.

    Parameters
    ----------
    log_prefix : str
        Name of the concrete manage task
    transform : Callable[[T_b], Iterable[T]]
        Function that transforms multiple documents task argument into single
        document task argument

    Returns
    -------
    Callable[[ManageDocTask[T]], ManageDocsTask[T_b]]
        Wrapper function for a task
    """

    def _inner_func(func: ManageDocTask[T]) -> ManageDocsTask[T_b]:
        async def _wrapper(
            session_id: str,
            content: T_b,
            logger: logging.Logger,
        ) -> ResponseFileActions:
            results = []
            logger.info(f"{log_prefix} documents: {content.document_ids}")
            for doc_id, x in zip(content.document_ids, transform(content)):
                try:
                    document_entry = manager.get_document_entry(
                        session_id, doc_id
                    )
                    code = func(session_id, x, logger)
                    if inspect.isawaitable(code):
                        code = await code
                    name = document_entry.name
                    tag = document_entry.tag
                except DocumentNotFoundError:
                    code = FileActionCode.NO_SUCH_FILE
                    name = "undefined"
                    tag = ""
                results.append(
                    FileAction(doc_id=doc_id, name=name, tag=tag, code=code)
                )
            return ResponseFileActions(file_actions=results)

        return _wrapper

    return _inner_func


#########################
# Manage user documents #
#########################


@worker_task(TaskType.ADD_COMPONENT)
def add_component(
    session_id: str,
    content: tuple[str, ChatId | None],
    logger: logging.Logger,
) -> ResponseFileActions:
    """
    Adds document associated with the given component to chat context.

    Parameters
    ----------
    session_id : str
        ID of the session
    content : tuple[str, ChatId | None]
        Name of the component. If chat ID is also specified,
        files will automatically be added to the chat
    logger : logging.Logger
        Object creating logs

    Returns
    -------
    ResponseFileActions
        Response information

    Raises
    ------
    OutOfMemoryError
        Raised when out of memory occurs. Files that were parsed normally stay
        in the database
    """
    from torch.cuda import OutOfMemoryError

    component, chat_id = content
    logger.info(f"Adding component {component}")

    results = []
    to_results = FileAction.from_file_description
    message = ""
    file_item = NewFileDescription(
        name="missing",
        tag=component,
        file_type="pdf",
        path=Path("missing"),
    )

    try:
        doc_id = manager.get_component_datasheet(
            id=session_id,
            component=component,
        )

        if doc_id:
            entry = manager.get_document_entry(session_id, doc_id)
            file_item.name = entry.name
            file_item.path = Path(entry.path)
        else:
            file_code = FileActionCode.FAILED_DATABASE

        if doc_id and chat_id:
            manager.add_to_chat(session_id, chat_id, doc_id)
            file_code = FileActionCode.LOADED

    except ChatDocumentAlreadyExistsError:
        file_code = FileActionCode.ALREADY_IN_CONTEXT
    except ValueError as error:
        logger.warning(error)
        file_code = FileActionCode.FAILED_DATABASE
    except OutOfMemoryError as error:
        logger.error(error)
        raise error
    results.append(to_results(file_item, doc_id, file_code))

    return ResponseFileActions(file_actions=results, message=message)


@worker_task(TaskType.REMOVE_COMPONENT)
def remove_component(
    session_id: str,
    content: tuple[str, ChatId],
    logger: logging.Logger,
) -> ResponseFileActions:
    """
    Removes document associated with the given component from chat context.

    Parameters
    ----------
    session_id : str
        ID of the session
    content : tuple[str, ChatId]
        Name of the component and chat ID
    logger : logging.Logger
        Object creating logs

    Returns
    -------
    ResponseFileActions
        Result of the task
    """
    component, chat_id = content

    results = []
    to_results = FileAction.from_file_description
    message = ""
    file_item = NewFileDescription(
        name="missing",
        tag=component,
        file_type="pdf",
        path=Path("missing"),
    )

    doc_id = manager.get_component_datasheet(
        id=session_id,
        component=component,
    )
    if doc_id:
        entry = manager.get_document_entry(session_id, doc_id)
        file_item.name = entry.name
        file_item.path = Path(entry.path)
    else:
        file_code = FileActionCode.FAILED_DATABASE

    try:
        if doc_id and chat_id:
            manager.remove_from_chat(session_id, chat_id, doc_id=doc_id)
            file_code = FileActionCode.REMOVED
    except ChatDocumentNotFoundError:
        file_code = FileActionCode.NO_SUCH_FILE

    results.append(to_results(file_item, doc_id, file_code))
    return ResponseFileActions(file_actions=results, message=message)


@worker_task(TaskType.ADD_USER_DOCS)
async def add_user_docs(
    session_id: str,
    content: tuple[list[NewFileDescription], ChatId | None],
    logger: logging.Logger,
) -> ResponseFileActions:
    """
    Processes the context files.

    Parameters
    ----------
    session_id : str
        ID of the session
    content : tuple[list[NewFileDescription], ChatId | None]
        List of file descriptions. If chat ID is also specified,
        files will automatically be added to the chat
    logger : logging.Logger
        Object creating logs

    Returns
    -------
    ResponseFileActions
        Response information

    Raises
    ------
    OutOfMemoryError
        Raised when out of memory occurs. Files that were parsed normally stay
        in the database
    """
    import tqdm
    from torch.cuda import OutOfMemoryError

    file_items, chat_id = content
    logger.info(
        "Received files "
        f"{[(f.name, f.tag, f.file_type) for f in file_items]}"
    )

    results = []
    to_results = FileAction.from_file_description
    message = ""

    for file_item in tqdm.tqdm(file_items):
        doc_id = None

        # Get source type
        if file_item.file_type not in SourceTypes.__members__.values():
            results.append(
                to_results(file_item, doc_id, FileActionCode.BAD_TYPE)
            )
            continue
        source_type = SourceTypes(file_item.file_type)

        # Add to database
        try:
            doc_id = await manager.add_to_database(
                id=session_id,
                path=str(file_item.path),
                source_type=source_type,
                tag=file_item.tag,
                name=file_item.name,
            )
            if chat_id:
                manager.add_to_chat(session_id, chat_id, doc_id)
            file_code = FileActionCode.LOADED
        except DocumentAlreadyExistsError:
            doc_id = manager.get_document_id(
                id=session_id,
                path=str(file_item.path),
                source_type=source_type,
                tag=file_item.tag,
                name=file_item.name,
            )
            if chat_id:
                manager.add_to_chat(session_id, chat_id, doc_id)
            file_code = FileActionCode.LOADED
        except ParserException as error:
            logger.warning(error)
            file_code = FileActionCode.FAILED_PARSE
        except ValueError as error:
            logger.warning(error)
            file_code = FileActionCode.FAILED_DATABASE
        except OutOfMemoryError as error:
            logger.error(error)
            raise error
        results.append(to_results(file_item, doc_id, file_code))

    return ResponseFileActions(file_actions=results, message=message)


@worker_task(TaskType.REFRESH_USER_DOCS)
@manage_user_task("Refresh")
async def refresh_user_docs(
    session_id: str,
    doc_id: ManageUserDocArgs,
    logger: logging.Logger,
) -> FileActionCode:
    """
    Refreshes document content.

    Parameters
    ----------
    session_id : str
        ID of the session
    doc_id : ManageUserDocArgs
        Content of the task
    logger : logging.Logger
        Object creating logs

    Returns
    -------
    FileActionCode
        Result of the task
    """
    try:
        await manager.refresh(session_id, doc_id)
        code = FileActionCode.REFRESHED
    except ParserException:
        code = FileActionCode.FAILED_PARSE
    return code


@worker_task(TaskType.REMOVE_USER_DOCS)
@manage_user_task("Remove")
def remove_user_docs(
    session_id: str,
    doc_id: ManageUserDocArgs,
    logger: logging.Logger,
) -> FileActionCode:
    """
    Removes user document from the server.

    Parameters
    ----------
    session_id : str
        ID of the session
    doc_id : ManageUserDocArgs
        Content of the task
    logger : logging.Logger
        Object creating logs

    Returns
    -------
    FileActionCode
        Result of the task
    """
    # TODO (achmutov): Implement user document removal
    # We should tackle somehow links from `chatDocuments` table
    return FileActionCode.FAILED_DATABASE


#########################
# Manage chat documents #
#########################


@worker_task(TaskType.ADD_CHAT_DOCS)
@manage_chat_task("Remove")
def add_chat_docs(
    session_id: str,
    content: ManageChatDocArgs,
    logger: logging.Logger,
) -> FileActionCode:
    """
    Removes a document from the server.

    Parameters
    ----------
    session_id : str
        ID of the session
    content : ManageChatDocArgs
        Content of the task
    logger : logging.Logger
        Object creating logs

    Returns
    -------
    FileActionCode
        Result of the task
    """
    doc_id, chat_id = content
    manager.add_to_chat(session_id, chat_id, doc_id)
    return FileActionCode.ADDED


@worker_task(TaskType.REMOVE_CHAT_DOCS)
@manage_chat_task("Remove")
def remove_chat_docs(
    session_id: str,
    content: ManageChatDocArgs,
    logger: logging.Logger,
) -> FileActionCode:
    """
    Removes a document from the server.

    Parameters
    ----------
    session_id : str
        ID of the session
    content : ManageChatDocArgs
        Content of the task
    logger : logging.Logger
        Object creating logs

    Returns
    -------
    FileActionCode
        Result of the task
    """
    doc_id, chat_id = content
    manager.remove_from_chat(session_id, chat_id, doc_id=doc_id)
    return FileActionCode.REMOVED


@worker_task(TaskType.LOAD_CHAT_DOCS)
@manage_chat_task("Load")
def load_chat_docs(
    session_id: str,
    content: ManageChatDocArgs,
    logger: logging.Logger,
) -> FileActionCode:
    """
    Loads a document to the context.

    Parameters
    ----------
    session_id : str
        ID of the session
    content : ManageChatDocArgs
        Content of the task
    logger : logging.Logger
        Object creating logs

    Returns
    -------
    FileActionCode
        Result of the task
    """
    doc_id, chat_id = content
    try:
        manager.add_to_context(session_id, chat_id, doc_id)
        code = FileActionCode.LOADED
    except DocumentAlreadyInContextError:
        code = FileActionCode.ALREADY_IN_CONTEXT
    return code


@worker_task(TaskType.UNLOAD_CHAT_DOCS)
@manage_chat_task("Unload")
def unload_chat_docs(
    session_id: str,
    content: ManageChatDocArgs,
    logger: logging.Logger,
) -> FileActionCode:
    """
    Unloads a document from the context.

    Parameters
    ----------
    session_id : str
        ID of the session
    content : ManageChatDocArgs
        Content of the task
    logger : logging.Logger
        Object creating logs

    Returns
    -------
    FileActionCode
        Result of the task
    """
    doc_id, chat_id = content
    try:
        manager.remove_from_context(session_id, chat_id, doc_id=doc_id)
        code = FileActionCode.UNLOADED
    except DocumentAlreadyNotInContextError:
        code = FileActionCode.ALREADY_NOT_IN_CONTEXT
    except ValueError:
        code = FileActionCode.FAILED_CONTEXT
    return code


@worker_task(TaskType.REMOVE_CHAT_DOCUMENT_BY_TAG)
def remove_chat_document_by_tag(
    session_id: str,
    content: ManageChatTag,
    logger: logging.Logger,
) -> FileActionCode:
    """
    Removes a document from the server.

    Parameters
    ----------
    session_id : str
        ID of the session
    content : ManageChatTag
        Content of the task
    logger : logging.Logger
        Object creating logs

    Returns
    -------
    FileActionCode
        Result of the task
    """
    (_, tag), (_, chat_id) = content
    manager.remove_from_chat(session_id, chat_id, tag=tag)

    code = FileActionCode.REMOVED
    action = FileAction(doc_id=0, name="", tag=tag, code=code)
    return ResponseFileActions(file_actions=[action])


@worker_task(TaskType.ADD_LOCAL_DOCS)
def add_local_docs(
    session_id: str, chat_id: ChatId, logger: logging.Logger
) -> FileActionCode:
    """
    Adds documents with local owner to chat context.

    Parameters
    ----------
    session_id : str
        ID of the session
    chat_id : ChatId
        Chat Id
    logger : logging.Logger
        Object creating logs

    Returns
    -------
    FileActionCode
        Result of the task
    """
    manager.add_local_docs(session_id, chat_id)
    return FileActionCode.ADDED


@worker_task(TaskType.CHAT_DOCUMENTS_INFO)
def chat_documents_info(
    session_id: str, chat_id: ChatId, logger: logging.Logger
) -> list[ResponseChatDocumentInfo]:
    """
    Collects information about chat documents.

    Parameters
    ----------
    session_id : str
        ID of the session
    chat_id : ChatId
        Chat Id
    logger : logging.Logger
        Object creating logs

    Returns
    -------
    list[ResponseChatDocumentInfo]
        Response with chat documents information
    """
    document_infos = [
        ResponseChatDocumentInfo(
            doc_id=doc_info.document.id,
            name=doc_info.document.name,
            tag=doc_info.document.tag,
            context=doc_info.chat.context,
        )
        for doc_info in manager.get_chat_document_entries(session_id, chat_id)
    ]

    msg = [(d.name, d.tag, d.context) for d in document_infos]
    logger.info(f"Document information requested: {msg}")
    return document_infos


@worker_task(TaskType.CHAT_CONTENT)
def chat_content(
    session_id: str, chat_id: ChatId, logger: logging.Logger
) -> ChatContent:
    """
    Collects information about chat history and context.

    Parameters
    ----------
    session_id : str
        ID of the session
    chat_id : ChatId
        Chat Id
    logger : logging.Logger
        Object creating logs

    Returns
    -------
    ChatContent
        Response with chat history and documents information
    """
    manager.new_chat(session_id, chat_id)

    document_infos = [
        ResponseChatDocumentInfo(
            doc_id=doc_info.document.id,
            name=doc_info.document.name,
            tag=doc_info.document.tag,
            context=doc_info.chat.context,
        )
        for doc_info in manager.get_chat_document_entries(session_id, chat_id)
    ]
    components = []
    for document in document_infos:
        try:
            manager.add_to_chat(session_id, chat_id, document.doc_id)
        except ChatDocumentAlreadyExistsError as error:
            logger.warning(error)
        try:
            doc_components = manager.get_document_components(
                session_id, document.doc_id
            )
            if doc_components:
                components.append(doc_components[0])
        except DocumentNotFoundError as error:
            logger.warning(error)

    history_entries = [
        ResponseHistoryEntry.from_history_entry(
            message="",
            history_entry=entry,
            get_components=lambda doc_id: manager.get_document_components(
                session_id, doc_id
            ),
        )
        for entry in manager.get_chat_history(session_id, chat_id)
    ]
    return ChatContent(
        history=history_entries,
        documents=document_infos,
        components=components,
        model=manager.get_model(session_id, chat_id),
    )


@worker_task(TaskType.GET_DOCUMENT_FILE)
def get_document_file(
    session_id: str,
    content: tuple[ChatId, DocId],
    logger: logging.Logger,
) -> ResponseDocumentFile:
    """
    Retrieves the location of the original file of a chat document.

    Parameters
    ----------
    session_id : str
        Session ID
    content : tuple[ChatId, DocId]
        Chat ID and ID of the document
    logger : logging.Logger
        Object creating logs

    Returns
    -------
    ResponseDocumentFile
        Response with the path and the name of the stored file

    Raises
    ------
    DocumentNotFoundError
        Raised when the document does not exist or is not accessible
        in the given chat and is neither owned by nor shared with
        the session user
    """
    chat_id, doc_id = content

    for doc_info in manager.get_chat_document_entries(session_id, chat_id):
        if doc_info.document.id == doc_id:
            return ResponseDocumentFile(
                path=doc_info.document.path,
                name=doc_info.document.name,
            )

    # Sources may point to copies which were removed from the chat after
    # the response was generated, so also allow documents the user can
    # view directly: owned or shared with them
    if manager.can_view_document(session_id, doc_id):
        entry = manager.get_document_entry(session_id, doc_id)
        return ResponseDocumentFile(path=entry.path, name=entry.name)

    raise DocumentNotFoundError(id=doc_id)


@worker_task(TaskType.TAG_OPTIONS)
def compose_tag_options(
    session_id: str, chat_id: ChatId, logger: logging.Logger
) -> ResponseOptions:
    """
    Collects information about files of a client.

    Parameters
    ----------
    session_id : str
        ID of the session
    chat_id : ChatId
        Chat Id
    logger : logging.Logger
        Object creating logs

    Returns
    -------
    ResponseOptions
        Response with a list of used tags
    """
    options = chain(
        manager.get_user_tags(session_id),
        manager.get_chat_tags(session_id, chat_id),
    )
    return ResponseOptions(
        type=SystemMessageType.INFO,
        message="",
        options=list(options),
    )


@worker_task(TaskType.CLEANUP)
def cleanup_expired_sessions(
    _session_id: None, expired_sessions: list[str], logger: logging.Logger
) -> None:
    """
    Cleans up after expired sessions.

    Parameters
    ----------
    _session_id : None
        ID of the session
    expired_sessions : list[str]
        List with IDs of expired sessions
    logger : logging.Logger
        Object creating logs
    """
    logger.info(f"Old sessions: {expired_sessions}")
    sleep(1)  # TODO: cleanup sessions
    return


@worker_task(TaskType.SETUP)
async def setup(
    _session_id: None,
    llm_parameters: tuple[str, Config],
    logger: logging.Logger,
) -> ComponentOptions:
    """
    Sets up session management.

    Parameters
    ----------
    _session_id : None
        ID of the session
    llm_parameters: tuple[str, Config]
        List with parameters used to set up LLM
    logger : logging.Logger
        Object creating logs

    Returns
    -------
    ComponentOptions
        Response with the result of the setup
    """
    from rich.console import Console
    from rich.pretty import pprint

    llm_model_name, config = llm_parameters
    logger.info(f"Model name: {llm_model_name}")
    logger.info("Config:")

    # Get entries with no empty values and unused models
    entries = config._entries
    model = get_model(llm_model_name)
    entries = {
        key: value
        for key, value in entries.items()
        if value
        and not (issubclass(key, ChatModel) and not issubclass(model, key))
    }

    # Pretty print used config
    pprint(entries, expand_all=True)

    console = Console()
    with console.status("Preparing environment\n"):
        await manager.prepare_model(
            llm_model_name,
            config,
        )

    logger.info("Model is prepared.")

    return ComponentOptions(
        type=SystemMessageType.INFO,
        message="Loaded model and database",
        components=[
            Component(name=name, url=url)
            for name, url in manager.get_components()
        ],
    )


@worker_task(TaskType.EXCEPTION)
def exception(
    session_id: str, exception_data: list[str], logger: logging.Logger
) -> None:
    """
    Sets up session management.

    Parameters
    ----------
    session_id : str
        ID of the session
    exception_data: list[str]
        List with exception description and stack trace
    logger : logging.Logger
        Object creating logs
    """
    manager.save_exception(session_id, exception_data[0], exception_data[1])


@worker_task(TaskType.RELOAD)
def reload(_session_id: None, _content: None, logger: logging.Logger):
    """
    Reloads the model.

    Parameters
    ----------
    _session_id : None
        ID of the session
    _content : None
        Redundant parameter to match required signature
    logger : logging.Logger
        Object creating logs
    """
    logger.warn("Reloading the model.")
    manager.reload()
    logger.warn("Model is reloaded.")


def picklable_exception(ex: Exception) -> Exception:
    """
    Returns an exception that can be safely sent to the server process.

    Parameters
    ----------
    ex : Exception
        Exception to verify

    Returns
    -------
    Exception
        The original exception if it is picklable, otherwise a plain
        exception with its class name and message
    """
    try:
        pickle.loads(pickle.dumps(ex))
    except Exception:
        return Exception(f"{type(ex).__name__}: {ex}")
    return ex


def clear_queue(ex: Exception) -> None:
    """
    Clears the input queue and for each result sets indicated exception.

    Parameters
    ----------
    ex : Exception
        Exception to be broadcasted
    """
    ex = picklable_exception(ex)
    SHARED_DICT["current_uuid"] = None
    while True:
        try:
            inp = SUBPROC_INPUT_Q.get(block=False)
        except (Empty, ValueError, KeyboardInterrupt):
            break

        SUBPROC_OUTPUT_Q.put(
            {
                "id": inp["id"],
                "result": ex,
                "exception": True,
            },
            block=True,
        )


async def _get_task(
    tasks_queue: Queue, poll_interval: float
) -> Optional[dict]:
    """
    Waits for a task from the multiprocessing queue.

    The blocking get runs in a separate thread, so it doesn't block
    the event loop.

    Parameters
    ----------
    tasks_queue : Queue
        Multiprocessing queue with incoming tasks
    poll_interval : float
        Maximum time in seconds to wait for a task in a single get call
        before checking the queue again

    Returns
    -------
    Optional[dict]
        Task to be handled, or None if the queue is closed or broken
    """
    while True:
        try:
            return await asyncio.to_thread(
                tasks_queue.get, True, poll_interval
            )
        except Empty:
            continue
        except (ValueError, OSError, EOFError):
            # Queue broken
            return None


async def _handle_task(
    results_queue: Queue,
    task: dict,
    semaphore: asyncio.BoundedSemaphore,
    logger: logging.Logger,
) -> None:
    """
    Executes a single task and puts its result into the results queue.

    The handler is selected based on the task type. Coroutine handlers
    are awaited, regular functions are called directly. Exceptions raised
    by the handler are sent back as the result instead of being propagated.

    Parameters
    ----------
    results_queue : Queue
        Multiprocessing queue for task results
    task : dict
        Task with its ID, session ID, type and content
    semaphore : asyncio.BoundedSemaphore
        Semaphore limiting the number of concurrently processed tasks,
        released when the task is finished
    logger : logging.Logger
        Object creating logs
    """
    try:
        logger.debug("Input %s", task)

        SHARED_DICT["current_uuid"] = task["id"]
        try:
            handler = MAP_TYPE_FUNCTION[task["type"]]
            if inspect.iscoroutinefunction(handler):
                task_result = await handler(
                    task["session_id"], task["content"], logger
                )
            else:
                task_result = handler(
                    task["session_id"], task["content"], logger
                )
            logger.debug("Results %s", task_result)

            result = {
                "id": task["id"],
                "result": task_result,
                "exception": False,
            }
        except Exception as ex:
            ex = picklable_exception(ex)
            if exception_handler := ExceptionHandler.dispatch(ex):
                ex = RecoverableException(ex)
                exception_handler.worker_handle(ex, logger)

            result = {"id": task["id"], "result": ex, "exception": True}

        results_queue.put(result)
    finally:
        semaphore.release()


def worker_main(
    input_q: Queue,
    output_q: Queue,
    logger: logging.Logger,
    stream_conn: Optional[Pipe] = None,
):
    """
    The main worker loop.

    Takes requests from input queue, process them based on TaskType,
    and returns results to the output queue.

    Parameters
    ----------
    input_q : Queue
        Queue with requests
    output_q : Queue
        Queue for results
    logger : logging.Logger
        Object creating logs
    stream_conn : Optional[Pipe]
        Write end of the pipe for streaming responses
    """
    global write_conn
    if stream_conn is not None:
        write_conn = stream_conn

    max_concurrency = 32
    poll_interval = 1

    async def loop():
        semaphore = asyncio.BoundedSemaphore(max_concurrency)

        async with asyncio.TaskGroup() as tg:
            while True:
                await semaphore.acquire()
                try:
                    task = await _get_task(input_q, poll_interval)
                except BaseException:
                    semaphore.release()
                    raise
                if task is None:
                    semaphore.release()
                    break

                tg.create_task(_handle_task(output_q, task, semaphore, logger))

    asyncio.run(loop())


def run_worker(
    input_q: Queue,
    output_q: Queue,
    logger: logging.Logger,
    stream_conn: Optional[Pipe] = None,
):
    """
    Starts the worker process.

    Parameters
    ----------
    input_q : Queue
        Queue with requests
    output_q : Queue
        Queue for results
    logger : logging.Logger
        Object creating logs
    stream_conn : Optional[Pipe]
        Write end of the pipe for streaming responses
    """
    from torch.multiprocessing import Process

    global WORKER_PROC
    WORKER_PROC = Process(
        name="worker",
        target=worker_main,
        args=(input_q, output_q, logger, stream_conn),
    )
    WORKER_PROC.daemon = True
    WORKER_PROC.start()


def run_background_communication():
    """
    Starts the thread for server-worker communication.
    """
    import coloredlogs

    logger = logging.getLogger(__name__)
    # logger.setLevel(logging.getLogger("uvicorn.asgi").level)
    stream_handler = logging.StreamHandler(sys.stdout)
    logger.addHandler(stream_handler)
    field_styles = coloredlogs.DEFAULT_FIELD_STYLES
    field_styles["levelname"] = {"color": "green"}
    coloredlogs.install(
        logger=logger,
        level=logging.getLogger("uvicorn.asgi").level,
        fmt="%(levelname)s: %(asctime)s [%(processName)s]: %(message)s",
        field_styles=field_styles,
    )

    output_q = Queue()
    read_conn, write_conn = Pipe()
    run_worker(get_subproc_input_q(), output_q, logger, write_conn)

    global read_stream_conn
    read_stream_conn = read_conn

    global BACKGROUND_TH
    BACKGROUND_TH = Thread(
        name="worker-server communication",
        target=wait_for_response,
        args=(get_subproc_input_q(), output_q, FUTURE_RESULTS, logger),
        daemon=True,
    )
    BACKGROUND_TH.start()


def add_request(
    type_: TaskType,
    session_id: str | None,
    content: WorkerFuncArgs,
) -> Tuple[Future, str]:
    """
    Adds the request to input queue.

    Parameters
    ----------
    type_ : TaskType
        Type of the request
    session_id : str | None
        ID of the session (not required only for TaskType.CLEANUP)
    content : WorkerFuncArgs
        Content of the request, depends on type_:
        * TaskType.PROMPT and TaskType.CLEANUP - list[str]
        * TaskType.CONTEXT - list[UploadFile]

    Returns
    -------
    Future
        Awaitable object which will return ResponseItem
    str
        UUID of the future
    """
    future = get_event_loop().create_future()
    uuid = uuid4()
    FUTURE_RESULTS[uuid] = future
    get_subproc_input_q().put(
        {
            "id": uuid,
            "session_id": session_id,
            "type": type_,
            "content": content,
        }
    )
    return future, uuid


def wait_for_response(
    input_q: "Queue",
    output_q: "Queue",
    future_results: dict[str, Future],
    logger: logging.Logger,
):
    """
    The main loop of the thread managing server-worker communication.

    Parameters
    ----------
    input_q : Queue
        Queue with requests
    output_q : Queue
        Queue with responses
    future_results : dict[str, Future]
        Storage with Future objects
    logger : logging.Logger
        Object creating logs
    """
    while THREAD_RUNNING:
        try:
            out = output_q.get(True, timeout=5)
        except Empty:
            continue
        logger.debug(out)
        id_ = out["id"]
        if id_ in future_results:
            if out["exception"]:
                future_results[id_].set_exception(out["result"])
            else:
                future_results[id_].set_result(out["result"])
            del future_results[id_]
        else:
            logger.error(f"{id_} received without future object associated")

    input_q.close()
    output_q.close()


def stop_all():
    """
    Stops both thread of server-worker communication and the worker process.
    """
    global THREAD_RUNNING, read_stream_conn, write_conn

    # Signal the background thread to leave its loop first so it stops
    # polling the queues and can be joined quickly.
    THREAD_RUNNING = False

    if read_stream_conn is not None:
        read_stream_conn.close()
        read_stream_conn = None
    if write_conn is not None:
        write_conn.close()
        write_conn = None

    if WORKER_PROC is not None:
        WORKER_PROC.kill()
        WORKER_PROC.join(timeout=5)
    if BACKGROUND_TH is not None:
        BACKGROUND_TH.join(timeout=5)

    try:
        mp_manager.shutdown()
    except Exception:
        pass
