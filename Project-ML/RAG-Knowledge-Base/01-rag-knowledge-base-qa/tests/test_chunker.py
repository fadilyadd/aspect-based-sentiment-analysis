"""
tests/test_chunker.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.chunker import DocumentChunker


def test_chunker_basic(single_document, chunker):
    chunks = chunker.chunk(single_document)
    assert len(chunks) > 0
    assert all(c.doc_id == "test_doc" for c in chunks)
    assert all(c.doc_title == "Test Document" for c in chunks)


def test_chunker_metadata(single_document, chunker):
    chunks = chunker.chunk(single_document)
    for c in chunks:
        assert c.id.startswith("test_doc_c")
        assert c.total_chunks == len(chunks)
        assert c.chunk_index >= 0
        assert c.content.strip()


def test_chunker_empty_doc(chunker):
    doc = {"id": "empty", "title": "Empty", "content": ""}
    chunks = chunker.chunk(doc)
    assert len(chunks) == 0


def test_chunker_long_doc(chunker):
    doc = {
        "id": "long",
        "title": "Long",
        "content": "Para " * 500,
    }
    chunks = chunker.chunk(doc)
    assert len(chunks) > 1
    assert all(len(c.content) <= 200 + 30 for c in chunks)


def test_chunk_all(sample_documents, chunker):
    chunks = chunker.chunk_all(sample_documents)
    assert len(chunks) > 0
    assert len(chunks) == sum(len(chunker.chunk(d)) for d in sample_documents)


def test_chunker_overlap(single_document, chunker):
    chunks = chunker.chunk(single_document)
    if len(chunks) >= 2:
        # Last 8 words of previous chunk should appear at start of next
        prev_words = chunks[0].content.split()[-8:]
        next_content = chunks[1].content
        overlap_found = any(w in next_content for w in prev_words[:3])
        assert overlap_found
