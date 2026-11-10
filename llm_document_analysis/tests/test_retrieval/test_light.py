# Copyright (c) 2026 Antmicro <www.antmicro.com>
#
# SPDX-License-Identifier: Apache-2.0


"""
Module for testing the LightRAG chunking and SQL paragraph insertion.
"""

import re

from llm_document_analysis.cli import LOCAL_ID
from llm_document_analysis.extract.formats import BBox, Document, Paragraph
from llm_document_analysis.retrieval.light import (
    LightRAGRetriever,
    _split_oversized_chunk,
    chunk_paragraphs,
)
from llm_document_analysis.retrieval.storage.entry import (
    DocumentInsertQueryWithHash,
)
from llm_document_analysis.retrieval.storage.sqlite import SqliteStorage
from llm_document_analysis.utils.global_types import SourceTypes


class FakeTokenizer:
    """Tokenizer counting one token per whitespace-separated word."""

    def encode(self, text: str):
        return text.split()


class FakeOffsetTokenizer:
    """Tokenizer with one token per word and offset mappings."""

    def encode(self, text: str, add_special_tokens: bool = True):
        ids = list(range(len(re.findall(r"\S+", text))))
        if add_special_tokens:
            ids = [-1] + ids + [-2]
        return ids

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = True,
        return_offsets_mapping: bool = False,
        **kwargs,
    ):
        result = {}
        if return_offsets_mapping:
            result["offset_mapping"] = [
                (match.start(), match.end())
                for match in re.finditer(r"\S+", text)
            ]
        return result


class FakeStorage:
    """Records calls to ``add_document_paragraphs``."""

    def __init__(self):
        self.calls = []

    def add_document_paragraphs(self, hash, paragraphs):
        self.calls.append((hash, list(paragraphs)))


def _make_entries() -> list[Paragraph]:
    return [
        Paragraph(
            headings=["H1"],
            sentences=["word " * 100],
            page=1,
            bbox=BBox(left=0, top=0, right=1, bottom=1),
        ),
        Paragraph(
            headings=["H2"],
            sentences=["word " * 100],
            page=2,
            bbox=BBox(left=2, top=2, right=3, bottom=3),
        ),
        Paragraph(
            headings=["H3"],
            sentences=["word " * 100],
            page=3,
            bbox=BBox(left=4, top=4, right=5, bottom=5),
        ),
    ]


def _make_doc() -> Document:
    return Document(
        path="test.pdf",
        source_type=SourceTypes.PDF,
        entries=_make_entries(),
    )


def test_chunk_paragraphs_groups_by_token_size():
    """Test that paragraphs are grouped and inherit first page/bbox."""
    chunks = chunk_paragraphs(
        _make_entries(), FakeTokenizer(), chunk_token_size=250
    )
    assert len(chunks) == 2
    # First chunk spans entries 0 and 1, inheriting entry 0's location
    assert chunks[0]["tokens"] == 200
    assert chunks[0]["page"] == 1
    assert chunks[0]["bbox"].left == 0
    assert chunks[0]["headings"] == ["H1"]
    assert len(chunks[0]["content"].split()) == 200
    # Second chunk is entry 2
    assert chunks[1]["tokens"] == 100
    assert chunks[1]["page"] == 3
    assert chunks[1]["bbox"].left == 4
    assert chunks[1]["headings"] == ["H3"]


def test_chunk_paragraphs_single_chunk():
    """Test that all paragraphs fit in one chunk when under the limit."""
    chunks = chunk_paragraphs(
        _make_entries(), FakeTokenizer(), chunk_token_size=1000
    )
    assert len(chunks) == 1
    assert chunks[0]["tokens"] == 300
    assert chunks[0]["page"] == 1
    assert len(chunks[0]["content"].split()) == 300


def test_chunking_closure_returns_chunks_and_inserts_sql():
    """Test the closure returns chunks and inserts them into the storage."""
    storage = FakeStorage()
    chunking_func = LightRAGRetriever._make_chunking_func(
        _make_doc(), storage, "hash123"
    )
    result = chunking_func(FakeTokenizer(), "ignored", None, False, 100, 250)

    assert len(result) == 2
    assert result[0]["chunk_order_index"] == 0
    assert result[1]["chunk_order_index"] == 1

    assert len(storage.calls) == 1
    doc_hash, paragraphs = storage.calls[0]
    assert doc_hash == "hash123"
    assert len(paragraphs) == 2
    # Each stored paragraph keeps the first source paragraph's location
    assert paragraphs[0].page == 1
    assert paragraphs[0].bbox.left == 0
    assert paragraphs[0].headings == ["H1"]
    assert paragraphs[1].page == 3
    assert paragraphs[1].bbox.left == 4
    # Stored sentences match the returned chunk content
    assert paragraphs[0].sentences[0] == result[0]["content"]
    assert paragraphs[1].sentences[0] == result[1]["content"]


def test_chunking_closure_without_storage():
    """Test that no SQL insertion happens when storage is None."""
    storage = None
    chunking_func = LightRAGRetriever._make_chunking_func(
        _make_doc(), storage, None
    )
    result = chunking_func(FakeTokenizer(), "ignored", None, False, 100, 250)
    assert len(result) == 2


def test_chunking_closure_persists_to_real_storage():
    """Test that the stored paragraphs are persisted with page and bbox."""
    doc_hash = "test_hash"
    storage = SqliteStorage(":memory:")
    storage.add_user(user_id=LOCAL_ID)
    storage.add_document(
        query=DocumentInsertQueryWithHash(
            path="test.pdf",
            owner_id=LOCAL_ID,
            source_type=SourceTypes.PDF.value,
            tag="",
            name="test.pdf",
            hash=doc_hash,
        )
    )

    chunking_func = LightRAGRetriever._make_chunking_func(
        _make_doc(), storage, doc_hash
    )
    result = chunking_func(FakeTokenizer(), "ignored", None, False, 100, 250)

    rows = storage.conn.execute(
        "SELECT page, bbox FROM paragraphs WHERE doc_hash = ?;",
        (doc_hash,),
    ).fetchall()
    assert len(rows) == len(result)
    pages = [row[0] for row in rows]
    assert pages == [1, 3]


def test_split_oversized_chunk_splits_within_limit():
    """Test that oversized chunks are split into pieces within the limit."""
    tokenizer = FakeOffsetTokenizer()
    content = "word " * 3000
    record = {
        "content": content,
        "tokens": 3002,
        "headings": ["H1"],
        "page": 7,
        "bbox": BBox(left=0, top=0, right=1, bottom=1),
    }
    pieces = _split_oversized_chunk(record, tokenizer, 1000)

    assert len(pieces) == 4
    for piece in pieces:
        assert len(tokenizer.encode(piece["content"])) <= 1000
        assert piece["headings"] == ["H1"]
        assert piece["page"] == 7
        assert piece["bbox"].left == 0
    assert "".join(piece["content"] for piece in pieces) == content


def test_split_oversized_chunk_within_limit_unchanged():
    """Test that chunks within the limit are returned unchanged."""
    tokenizer = FakeOffsetTokenizer()
    record = {
        "content": "word " * 10,
        "tokens": 12,
        "headings": [],
        "page": None,
        "bbox": None,
    }
    pieces = _split_oversized_chunk(record, tokenizer, 1000)
    assert pieces == [record]


def test_chunk_paragraphs_splits_oversized_entry():
    """Test that oversized entries are split and the hard limit is kept."""
    tokenizer = FakeOffsetTokenizer()
    entries = [
        Paragraph(headings=["H1"], sentences=["word " * 3000]),
        Paragraph(headings=["H2"], sentences=["short text"]),
    ]
    chunks = chunk_paragraphs(entries, tokenizer, 1200, 1000)

    assert len(chunks) == 5
    for chunk in chunks:
        assert len(tokenizer.encode(chunk["content"])) <= 1000
    assert (
        "".join(chunk["content"] for chunk in chunks)
        == "word " * 3000 + "short text"
    )
