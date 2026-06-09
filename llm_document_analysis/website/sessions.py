# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module with class and methods for session management.
"""

from abc import ABC, abstractmethod
from asyncio import gather
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from os import environ
from typing import Callable

from fastapi import Request

from llm_document_analysis.website.events import sio
from llm_document_analysis.website.message_types import ClientStatusCode

JWT_SECRET = environ.get("JWT_SECRET", None)
ALGORITHM = "HS256"

SESSION_KEY = "session_id"
TOKEN_KEY = "token"
REFRESH_KEY = "refresh_token"


class Sessions(ABC):
    """
    Abstract session database representation.
    """

    def __init__(self):
        """
        Constructor which makes sure the `JWT_SECRET` is set.
        """
        assert (
            JWT_SECRET is not None
        ), "Please set `JWT_SECRET` environmental variable"

    @abstractmethod
    def get_tokens(self, session_id: str) -> tuple[str, str]:
        """
        Returns both token and refresh token.

        Parameters
        ----------
        session_id : str
            ID of the session

        Returns
        -------
        str
            Token
        str
            Refresh token
        """
        ...

    @abstractmethod
    def get_expires(self, session_id: str) -> datetime:
        """
        Returns the expiration date.

        Parameters
        ----------
        session_id : str
            ID of the session

        Returns
        -------
        datetime
            The expiration date
        """
        ...

    @abstractmethod
    def has_session(self, session_id: str) -> bool:
        """
        Whether the session exists in database.

        Parameters
        ----------
        session_id : str
            ID of the session

        Returns
        -------
        bool
            True if session exists, False otherwise
        """
        ...

    def _validate_token(
        self, request: Request, token_id: int = 0
    ) -> tuple[bool, bool, str | None]:
        """
        Checks whether token is valid.

        Parameters
        ----------
        request : Request
            Object containing request metadata
        token_id : int
            Whether to check token (0) or refresh token (1)

        Returns
        -------
        bool
            Whether token is valid
        bool
            Whether token should be refreshed
        str | None
            Session ID associated with the token
        """
        import jwt

        session = request.cookies.get(SESSION_KEY, None)
        token = request.cookies.get(TOKEN_KEY, None)
        refresh_token = request.cookies.get(REFRESH_KEY, None)
        if not (session and refresh_token and self.has_session(session)):
            return False, False, None
        if token_id == 1:
            return True, False, session
        if not token:
            return False, True, session

        time = self.get_expires(session) - datetime.now(tz=timezone.utc)
        if time <= timedelta(minutes=0):
            return False, False, session
        decoded_token = jwt.decode(
            [token, refresh_token][token_id], JWT_SECRET, algorithms=ALGORITHM
        )
        original_token = self.get_tokens(session)[token_id]
        return decoded_token == original_token, time <= timedelta(
            minutes=2
        ), session

    def validate_session(
        self, request: Request
    ) -> tuple[bool, bool, str | None]:
        """
        Validates token.

        Parameters
        ----------
        request : Request
            Object containing request metadata

        Returns
        -------
        bool
            Whether token is valid
        bool
            Whether token should be refreshed
        str | None
            Session ID associated with the token
        """
        return self._validate_token(request, 0)

    def validate_refresh_session(
        self, request: Request
    ) -> tuple[bool, bool, str | None]:
        """
        Validates refresh token.

        Parameters
        ----------
        request : Request
            Object containing request metadata

        Returns
        -------
        bool
            Whether refresh token is valid
        bool
            Whether token should be refreshed
        str | None
            Session ID associated with the token
        """
        return self._validate_token(request, 1)

    @abstractmethod
    def add_session(
        self,
        session_id: str,
        token: dict,
        refresh_token: dict,
        expires: datetime,
    ):
        """
        Adds new session to the database or updates existing one.

        Parameters
        ----------
        session_id : str
            Id of the session
        token : dict
            Token - not encoded
        refresh_token : dict
            Refresh token - not encoded
        expires : datetime
            The expiration date
        """
        ...

    @abstractmethod
    async def remove_session(self, session_id: str):
        """
        Removes existing session.

        Parameters
        ----------
        session_id : str
            ID of the session to be removed
        """
        ...

    @abstractmethod
    async def cleanup_expired_sessions(self) -> list[str]:
        """
        Iterates over existing sessions and removes the expired ones.

        Returns
        -------
        list[str]
            List with IDs of expired sessions.
        """
        ...


@dataclass
class WebSocketConnection:
    """Connection for asynchronous event handling."""

    socket_id: str


@dataclass
class Session:
    """Session representation for a connection."""

    bearer: str
    refresh_bearer: str
    expires: datetime
    connections: list[WebSocketConnection] = None
    status: ClientStatusCode = None


class InMemorySessions(Sessions):
    """
    Session database stored in server memory.
    """

    def __init__(self, websocket_limit: int = 5):
        """
        Creates instance of the InMemorySessions.

        Parameters
        ----------
        websocket_limit : int
            Maximum number of websocket connections per session.
        """
        super().__init__()
        self.data: dict[str, Session] = {}
        self.default_status = ClientStatusCode.CONNECTED
        self.websocket_limit = websocket_limit

    def get_tokens(self, session_id: str) -> tuple[str, str]:
        """
        Returns both token and refresh token.

        Parameters
        ----------
        session_id : str
            ID of the session

        Returns
        -------
        str
            Token
        str
            Refresh token
        """
        if session_id not in self.data:
            return None, None
        return (
            self.data[session_id].bearer,
            self.data[session_id].refresh_bearer,
        )

    def get_expires(self, session_id: str) -> datetime:
        """
        Returns the expiration date.

        Parameters
        ----------
        session_id : str
            ID of the session

        Returns
        -------
        datetime
            The expiration date
        """
        if session_id not in self.data:
            return None
        return self.data[session_id].expires

    def has_session(self, session_id: str) -> bool:
        """
        Whether the session exists in database.

        Parameters
        ----------
        session_id : str
            ID of the session

        Returns
        -------
        bool
            True if session exists, False otherwise
        """
        return session_id in self.data

    def add_session(
        self,
        session_id: str,
        token: str,
        refresh_token: str,
        expires: datetime,
    ):
        """
        Adds new session to the database or updates existing one.

        Parameters
        ----------
        session_id : str
            Id of the session
        token : str
            Token - not encoded
        refresh_token : str
            Refresh token - not encoded
        expires : datetime
            The expiration date
        """
        if session := self.data.get(session_id):
            session.bearer = token
            session.refresh_bearer = refresh_token
            session.expires = expires
        else:
            self.data[session_id] = Session(
                bearer=token,
                refresh_bearer=refresh_token,
                expires=expires,
                connections=[],
            )

    async def remove_session(self, session_id: str):
        """
        Removes existing session.

        Parameters
        ----------
        session_id : str
            ID of the session to be removed
        """
        if session_id in self.data:
            await self.remove_connection(session_id)
            del self.data[session_id]

    async def add_connection(self, session_id: str, socket_id: str):
        """
        Adds WebSocket connection to the database.

        Connections from the same session are stored together.
        However, if their amount exceeds the `websocket_limit`, the oldest
        is removed.

        Parameters
        ----------
        session_id : str
            Id of the session
        socket_id : str
            Id of the socket to be added.

        """
        if session := self.data.get(session_id):
            if len(session.connections) == self.websocket_limit:
                await sio.disconnect(session.connections[0].socket_id)
                session.connections = session.connections[1:]
            session.connections.append(WebSocketConnection(socket_id))

    async def remove_connection(self, session_id: str, socket_id: str = ""):
        """
        Removes the websocket connection from the database.

        If the `socket_id` is not supplied, all websocket
        connections under the provided `session_id` get removed.

        Parameters
        ----------
        session_id : str
            ID of the session.
        socket_id : str
            Id of the websocket to be removed.
        """
        if session := self.data.get(session_id):
            for connection in session.connections[:]:
                if connection.socket_id == socket_id or not socket_id:
                    session.connections.remove(connection)
                    await sio.disconnect(connection.socket_id)
                    break

    def get_status(self, session_id: str) -> ClientStatusCode:
        """
        Returns the status of the current user.

        Parameters
        ----------
        session_id : str
            ID of the session

        Returns
        -------
        ClientStatusCode
            Status code of the client
        """
        if session := self.data.get(session_id):
            return session.status

    def update_status(
        self, session_id: str, status: ClientStatusCode = None
    ) -> list[tuple[str, ClientStatusCode]]:
        """
        Generate the list of status updates that need to be made
        to the connections in the session.

        Parameters
        ----------
        session_id : str
            ID of the session
        status : ClientStatusCode
            Status of the client

        Returns
        -------
        list[tuple[str, ClientStatusCode]]
            List of pairs of `socket_id` and `status`,
            which should be emitted to the clients.
        """
        to_update: list[tuple[str, ClientStatusCode]] = []

        status = status if status else self.default_status
        if session := self.data.get(session_id):
            if session.status != status and session.connections:
                session.status = status
                for connection in session.connections:
                    to_update.append((connection.socket_id, status))

        return to_update

    def set_default_status(self, status: ClientStatusCode):
        """
        Sets default status.

        It can be used for global events, e.g. loading the LLM.

        Parameters
        ----------
        status : ClientStatusCode
            Status of the client
        """
        self.default_status = status

    def broadcast(
        self,
        status: ClientStatusCode = None,
        predicate: Callable[[Session], bool] = None,
    ) -> list[tuple[str, ClientStatusCode]]:
        """
        Broadcast the message to multiple sessions.

        Parameters
        ----------
        status : ClientStatusCode
            Status of the client. If none, the default status is chosen
        predicate : Callable[[Session], bool]
            Filters sessions by the predicate

        Returns
        -------
        list[tuple[str, ClientStatusCode]]
            List of pairs of the `socket_id` and a new status of that socket.
        """
        to_update = []
        status = status if status else self.default_status
        items = self.data.items()
        if predicate:
            items = filter(lambda x: predicate(x[1]), items)

        for session_id, _ in items:
            to_update.extend(self.update_status(session_id, status))
        return to_update

    async def cleanup_expired_sessions(self) -> list[str]:
        """
        Iterates over existing sessions and removes the expired ones.

        Returns
        -------
        list[str]
            List with IDs of expired sessions.
        """
        now = datetime.now(tz=timezone.utc)
        old_sessions_keys = []
        old_sessions_futures = []
        for key, value in list(self.data.items()):
            if now > value.expires:
                old_sessions_keys.append(key)
                old_sessions_futures.append(self.remove_session(key))
        await gather(*old_sessions_futures)
        return old_sessions_keys
