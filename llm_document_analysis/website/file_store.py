# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module containing FileStore and its helper classes.
"""
import asyncio
import hashlib
import io
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator, Awaitable, Callable, Iterator, Optional

from llm_document_analysis.config import Configurable


class UrlCache:
    """
    Dictionary based URL cache.
    """

    def __init__(self):
        self._db = {}

    def get(self, url: str) -> str | None:
        return self._db.get(url)

    def update(self, url: str, hash: str) -> None:
        self._db[url] = hash


@dataclass
class FileStoreEntry:
    """
    FileStore document add result.

    Contains hash and path of the added document.
    """

    hash: str
    path: Path


class FileStore(Configurable):
    """
    File storage with deduplication.
    """

    def __init__(
        self,
        root: str | os.PathLike[str] = ".file_store",
        buf_size: int = 1048576,
        user_agent: Optional[str] = None,
        timeout: int = 5,
        hash_method=hashlib.sha1,
    ) -> None:
        self._hash_method = hash_method
        self._buf_size = buf_size

        self._root = Path(root)
        self._root.mkdir(parents=True, exist_ok=True)

        self._tmp = self._root / "tmp"
        self._tmp.mkdir(parents=True, exist_ok=True)

        self._files = self._root / "files"
        self._files.mkdir(parents=True, exist_ok=True)

        self._url_cache = UrlCache()

        # TODO: those should be changed to something garbage collectable
        self._url_cache_lock = defaultdict(asyncio.Lock)
        self._hash_lock = defaultdict(asyncio.Lock)

        self._user_agent = user_agent
        self._timeout = timeout

        # Cache modules
        import aiofiles.os  # noqa: F401
        import aiofiles.ospath  # noqa: F401

    async def add_from_url(self, url: str) -> FileStoreEntry:
        """
        Add a document from the URL. It is assumed that each URL maps
        to a specific document.

        Parameters
        ----------
        url : str
            URL to a specific document.

        Returns
        -------
        FileStoreEntry
            Path and hash of the added file.
        """
        import aiohttp

        async with self._url_cache_lock[url]:
            if hash := self._url_cache.get(url):
                return self.from_hash(hash)

            headers = {}
            if self._user_agent:
                headers["User-Agent"] = self._user_agent

            timeout = self._timeout

            async with aiohttp.ClientSession() as session:
                async with session.get(
                    url, headers=headers, timeout=timeout
                ) as r:
                    r.raise_for_status()
                    entry = await self._add_from_chunks(
                        r.content.iter_chunked(self._buf_size)
                    )

            self._url_cache.update(url, entry.hash)
        return entry

    async def add_from_fp(self, fp: io.IOBase) -> FileStoreEntry:
        """
        Add a document from the file object.

        Parameters
        ----------
        fp : io.IOBase
            File object containing a document.

        Returns
        -------
        FileStoreEntry
            Path and hash of the added file.
        """
        reader = io.BufferedReader(fp)

        def to_chunks():
            while not fp.closed and (buff := reader.read(self._buf_size)):
                yield buff

        return await self._add_from_chunks(to_chunks())

    async def add_from_path(
        self, path: str | os.PathLike[str]
    ) -> FileStoreEntry:
        """
        Add a document from the path.

        Parameters
        ----------
        path : str | os.PathLike[str]
            Path to a document.

        Returns
        -------
        FileStoreEntry
            Path and hash of the added file.
        """
        import aiofiles

        async with aiofiles.open(path, "rb") as f:

            async def to_chunks():
                while not await f.closed and (
                    buff := await f.read(self._buf_size)
                ):
                    yield buff

        return await self._add_from_chunks(to_chunks())

    async def _add_from_chunks(
        self, chunks: Iterator[bytes] | AsyncIterator[bytes]
    ) -> FileStoreEntry:
        import aiofiles
        import aiofiles.os
        import aiofiles.ospath

        async with aiofiles.tempfile.NamedTemporaryFile(
            "wb", dir=self._tmp
        ) as tmp_file:
            hasher = self._hash_method()

            async def hash_write_callback(chunk):
                await tmp_file.write(chunk)
                hasher.update(chunk)

            if hasattr(chunks, "__aiter__") or hasattr(chunks, "__anext__"):
                await self.__chunks_async_iter(chunks, hash_write_callback)
            else:
                await self.__chunks_iter(chunks, hash_write_callback)

            hash = hasher.hexdigest()
            res_path = self._path_from_hash(hash)

            async with self._hash_lock[hash]:
                if not await aiofiles.ospath.exists(res_path):
                    await aiofiles.os.link(tmp_file.name, res_path)

        return self.from_hash(hash)

    async def __chunks_async_iter(
        self,
        chunks: AsyncIterator[bytes],
        func: Callable[[bytes], Awaitable[None]],
    ):
        async for chunk in chunks:
            await func(chunk)

    async def __chunks_iter(
        self, chunks: Iterator[bytes], func: Callable[[bytes], Awaitable[None]]
    ):
        for chunk in chunks:
            await func(chunk)

    def _path_from_hash(self, hash: str):
        l1 = hash[0:2]
        l2 = hash[2:4]

        (self._files / l1 / l2).mkdir(parents=True, exist_ok=True)

        return self._files / l1 / l2 / hash

    def from_hash(self, hash: str):
        path = self._path_from_hash(hash)
        if not path.is_file():
            raise ValueError(f"'{path}' is not a file.")

        return FileStoreEntry(hash, path)

    @classmethod
    def config_name(cls):
        return "file_store"
