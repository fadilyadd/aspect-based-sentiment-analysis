"""
tests/conftest.py — pytest fixtures.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from src.config import SAMPLE_DOCUMENTS


@pytest.fixture
def sample_documents():
    return SAMPLE_DOCUMENTS


@pytest.fixture
def single_document():
    return {
        "id": "test_doc",
        "title": "Test Document",
        "category": "Test",
        "content": "Ini adalah dokumen uji coba untuk testing.\nParagraph kedua berisi informasi penting.\nParagraph ketiga melengkapi informasi.",
    }


@pytest.fixture
def chunker():
    from src.chunker import DocumentChunker
    return DocumentChunker(chunk_size=200, overlap=30)


@pytest.fixture
def embedder():
    from src.embedder import Embedder
    e = Embedder()
    e.load()
    return e
