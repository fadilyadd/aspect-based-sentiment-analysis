"""
src/types.py — Typed dataclasses for the RAG pipeline.
"""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Chunk:
    """A single document chunk."""
    id: str
    doc_id: str
    doc_title: str
    content: str
    chunk_index: int
    total_chunks: int


@dataclass
class RetrievedChunk:
    """A chunk returned from the retriever with its relevance score."""
    chunk: Chunk
    relevance_score: float


@dataclass
class Source:
    """A source document cited in the answer."""
    doc_id: str
    title: str
    chunk_content: str
    relevance: float


@dataclass
class GenerationOutput:
    """Output from the LLM generator."""
    answer: str
    sources: list[Source]
    confidence: float
    method: str  # 'ollama', 'groq', 'extractive'


@dataclass
class QAOutput:
    """Final Q&A output returned to the user."""
    query: str
    answer: str
    sources: list[dict]
    confidence: float
    retrieval_method: str
    generation_method: str
    chunks_retrieved: int
    latency_ms: int
    processed_at: str
