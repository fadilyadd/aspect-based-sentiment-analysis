"""
src/pipeline.py — Full RAG pipeline orchestrator.
"""
from dataclasses import asdict
from datetime import datetime
from typing import Optional

from .chunker import DocumentChunker
from .embedder import Embedder
from .vector_store import VectorStore
from .retriever import Retriever
from .generator import Generator
from .types import QAOutput
from .config import CHUNK_SIZE, CHUNK_OVERLAP, TOP_K, SIMILARITY_THRESHOLD


class KnowledgeBaseQA:
    """
    End-to-end RAG pipeline for document Q&A.

    Usage:
        qa = KnowledgeBaseQA()
        qa.load_documents(sample_documents)
        result = qa.ask("Apa kebijakan cuti tahunan?")
        print(result.answer)
    """

    def __init__(self, groq_api_key: Optional[str] = None):
        self.chunker = DocumentChunker(chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
        self.embedder = Embedder()
        self.vector_store = VectorStore(self.embedder)
        self.retriever = Retriever(
            self.vector_store,
            self.embedder,
            top_k=TOP_K,
            similarity_threshold=SIMILARITY_THRESHOLD,
        )
        self.generator = Generator(groq_api_key=groq_api_key)
        self._loaded = False

    def load_documents(self, documents: list[dict]) -> int:
        """Load and index documents into the vector store."""
        self.embedder.load()

        chunks = self.chunker.chunk_all(documents)
        print(f"[QA] Chunked {len(documents)} documents into {len(chunks)} chunks")

        self.vector_store.add_chunks(chunks)
        self._loaded = True
        return len(chunks)

    def load_from_disk(self, path: Optional[str] = None) -> bool:
        """Load pre-built ChromaDB index from disk."""
        self.embedder.load()
        if path:
            loaded = self.vector_store.load(path)
        else:
            loaded = self.vector_store.load(str(self.vector_store.persist_dir))
        self._loaded = loaded
        return loaded

    def save_to_disk(self, path: Optional[str] = None):
        """Save the vector store to disk."""
        self.vector_store.save(path or str(self.vector_store.persist_dir))

    def ask(self, query: str, top_k: Optional[int] = None) -> QAOutput:
        """
        Ask a question to the knowledge base.

        Args:
            query: Question in natural language (Bahasa Indonesia)
            top_k: Number of chunks to retrieve (overrides default)

        Returns:
            QAOutput with answer, sources, confidence, and metrics
        """
        if not self._loaded:
            return QAOutput(
                query=query,
                answer="Knowledge base belum dimuat. Gunakan load_documents() terlebih dahulu.",
                sources=[],
                confidence=0.0,
                retrieval_method="none",
                generation_method="none",
                chunks_retrieved=0,
                latency_ms=0,
                processed_at=datetime.now().isoformat(),
            )

        import time
        start = time.time()

        retrieved = self.retriever.retrieve(query, top_k=top_k)
        generated = self.generator.generate(query, retrieved)

        latency_ms = int((time.time() - start) * 1000)

        sources = [
            {
                "title": s.title,
                "doc_id": s.doc_id,
                "relevance": s.relevance,
                "content": s.chunk_content,
            }
            for s in generated.sources
        ]

        return QAOutput(
            query=query,
            answer=generated.answer,
            sources=sources,
            confidence=generated.confidence,
            retrieval_method="chromadb",
            generation_method=generated.method,
            chunks_retrieved=len(retrieved),
            latency_ms=latency_ms,
            processed_at=datetime.now().isoformat(),
        )

    def __len__(self) -> int:
        return len(self.vector_store)
