# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
The module is a wrapper around server that lets establish a connection,
send prompts, manage files and the context, receive responses.
It mimics the frontend.
"""

import json
import logging
import queue

import requests

from llm_document_analysis.retrieval.storage.entry import ChatId, DocId


class User:
    """
    Class simulates user activity, including: connecting,
    sending and receiving prompts, files and context management.
    """

    def __init__(
        self,
        protocol: str = "http",
        server_ip: str = "0.0.0.0",
        server_port: int = 7777,
        timeout: int = 30,
    ) -> None:
        """
        Initialises session, the internal queue and establishes
        connection to the backend.

        Parameters
        ----------
        protocol : str
            Protocol used to establish connection to the backend.
        server_ip : str
            IP address (either IPv4 or IPv6) used to connect to the backend.
        server_port : int
            Port used to connect to the backend.
        timeout: int
            Timeout in seconds
        """
        self._timeout = timeout
        self._address = f"{protocol}://{server_ip}:{server_port}/"
        self._endpoints = {
            "new_session": "new_session",
            "new_chat": "session/new_chat",
            "refresh_session": "session/refresh_session",
            "send_prompt": "session/prompt",
            "add_document": "session/add_user_docs",
            "remove_document": "session/remove_chat_docs",
            "load_document": "session/load_chat_docs",
            "unload_document": "session/unload_chat_docs",
            "list_documents": "session/files_info",
        }

        self._session = requests.Session()
        self._responses: queue.Queue = queue.Queue()

        # Connect to the server.
        self._send_request(
            endpoint="new_session",
            method="post",
            store_response=False,
            json={"id": "placeholder"},
        )
        self.chat_id: ChatId = self._send_request(
            endpoint="new_chat", method="get", store_response=False
        ).json()["id"]

    def send_prompt(self, prompt: str):
        """
        Sends a prompt, puts a response into the internal queue.

        Parameters
        ----------
        prompt : str
            Prompt passed to the LLM.
        """
        self._send_request(
            endpoint="send_prompt",
            method="post",
            json={"prompt": prompt, "chat_id": self.chat_id},
        )

    def receive_response(self) -> str | None:
        """
        Returns a response from the oldest prompt sent
        and removes in from the internal queue.

        Returns
        -------
        str | None
            Response to the sent prompt or info received after
            sending a command. If no responses are available,
            return `None`.
        """
        if self._responses.empty():
            return None

        return self._responses.get()

    def refresh_session(self):
        """
        Refreshes a client's session.
        """
        self._send_request(endpoint="refresh_session", method="get")

    def get_responses(self) -> list[dict]:
        """
        Returns all messages.

        Returns all messages received during object's lifetime
        in a single list. Clears the internal queue.

        Returns
        -------
        list[str]
            All messages received during object's lifetime.
        """
        response_list = []
        while not self._responses.empty():
            response = self._responses.get()
            response = json.loads(response.content)
            if isinstance(response, list):
                response = response[0]
            response_list.append(response)

        return response_list

    def add_document(
        self, file_path: str, tag: str = "", file_type: str = "html"
    ) -> DocId:
        """
        Adds the given document to the database.

        Requires document file with its tags and file type.
        Puts response into the internal queue.
        A failed attempt generates: {"type":"info","message":""}
        A successful one: {"type":"info","message":"1 files uploaded."}

        Parameters
        ----------
        file_path : str
            Relative or absolute path to the file that is being uploaded.
        tag : str
            Tag associated with the uploaded document.
        file_type : str
            Type of document, either "html" or "sphinx_text" or "raw".
        """
        with open(file_path, "rb") as fd:
            files = {"files": fd}
            data = {
                "urls": [],
                "file_types": file_type,
                "tags": tag,
                "chat_id": self.chat_id,
            }

            response = self._send_request(
                endpoint="add_document", method="post", files=files, data=data
            ).json()
            first_document = response["file_actions"][0]
            return first_document["doc_id"]

    def load_document(self, doc_id: DocId):
        """
        Loads the previously uploaded document to the context.

        Parameters
        ----------
        filename : list[str] | None
            Filename of a file to load.
        tag : str
            Tag of a document.

        Raises
        ------
        ValueError
            Raised if no filename or no tag was provided.
        """
        data = {"document_ids": [doc_id], "chat_id": self.chat_id}
        self._send_request(endpoint="load_document", method="post", json=data)

    def list_documents(self):
        """
        Requests a list of documents.

        Request the list of uploaded documents, both loaded and not loaded
        into the context. This list is put into the internal list.

        Parameters
        ----------
        filenames : list[str] | None
            List of filenames to load.
        tags : list[str] | None
            List of tags, order has to correspond to the order in `filenames`.
        """
        data = {"id": self.chat_id}
        self._send_request(endpoint="list_documents", method="get", json=data)

    def unload_document(self, doc_id: DocId):
        """Unloads the requested documents from the context."""
        data = {"document_ids": [doc_id], "chat_id": self.chat_id}
        self._send_request(
            endpoint="unload_document", method="post", json=data
        )

    def remove_document(self, doc_id: DocId):
        """
        Removes an uploaded document from the database.

        Parameters
        ----------
        filename :str
            Filename of a file to load.
        tag : str
            Tag associated with a file.
        """
        data = {"document_ids": [doc_id], "chat_id": self.chat_id}
        self._send_request(
            endpoint="remove_document", method="post", json=data
        )

    def _send_request(
        self, endpoint: str, store_response=True, **kwargs
    ) -> requests.Response:
        if endpoint not in self._endpoints:
            raise ValueError(
                f"""An attempt to send a request
                to an unknown endpoint: `{endpoint}`."""
            )

        response = self._session.request(
            url=self._address + self._endpoints[endpoint],
            timeout=self._timeout,
            **kwargs,
        )

        logging.debug(
            "Request sent. Endpoint: `%s` Request body: `%s`",
            endpoint,
            response.request.body,
        )

        if response.status_code != 200:
            raise ConnectionError(
                f"Error: {response.status_code}, {response.json()}"
            )

        if store_response:
            self._responses.put(response)

        return response
