"""
tests/test_pipeline.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline import KnowledgeBaseQA
from src.config import SAMPLE_DOCUMENTS


def test_pipeline_initialization():
    qa = KnowledgeBaseQA()
    assert qa._loaded is False


def test_pipeline_load_documents():
    qa = KnowledgeBaseQA()
    n = qa.load_documents(SAMPLE_DOCUMENTS)
    assert n > 0
    assert qa._loaded is True
    assert len(qa) > 0


def test_pipeline_ask_returns_output():
    qa = KnowledgeBaseQA()
    qa.load_documents(SAMPLE_DOCUMENTS)
    result = qa.ask("Berapa hari cuti tahunan?")
    assert result.query == "Berapa hari cuti tahunan?"
    assert result.answer
    assert result.latency_ms >= 0
    assert result.generation_method in ("ollama", "groq", "extractive", "none")
    assert result.chunks_retrieved >= 0


def test_pipeline_ask_not_loaded():
    qa = KnowledgeBaseQA()
    result = qa.ask("Pertanyaan sebelum load")
    assert "belum dimuat" in result.answer.lower()
    assert result.confidence == 0.0


def test_pipeline_ask_top_k_override():
    qa = KnowledgeBaseQA()
    qa.load_documents(SAMPLE_DOCUMENTS)
    result = qa.ask("Apa kebijakan kerja remote?", top_k=3)
    assert result.chunks_retrieved <= 3


def test_pipeline_len():
    qa = KnowledgeBaseQA()
    qa.load_documents(SAMPLE_DOCUMENTS)
    assert len(qa) > 0
