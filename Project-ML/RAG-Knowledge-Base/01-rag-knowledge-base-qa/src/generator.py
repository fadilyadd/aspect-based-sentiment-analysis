"""
src/generator.py — LLM generation (Ollama / Groq / Extractive fallback).
"""
import os
from typing import Optional

import httpx

from .types import RetrievedChunk, GenerationOutput, Source
from .config import (
    SYSTEM_PROMPT,
    GROQ_API_URL,
    DEFAULT_GROQ_MODEL,
    MAX_TOKENS,
    TEMPERATURE,
    OLLAMA_HOST,
    OLLAMA_MODEL,
)


class Generator:
    """
    Generate answers using retrieved context.

    Priority: Ollama (local) → Groq API → Extractive (offline fallback)

    Usage:
        generator = Generator(api_key=None)
        output = generator.generate("Apa cuti tahunan?", retrieved_chunks)
    """

    def __init__(self, groq_api_key: Optional[str] = None):
        self.groq_api_key = groq_api_key or os.environ.get("GROQ_API_KEY")
        self.ollama_host = OLLAMA_HOST
        self.ollama_model = OLLAMA_MODEL

    def generate(
        self,
        query: str,
        retrieved_chunks: list[RetrievedChunk],
    ) -> GenerationOutput:
        """
        Generate answer from retrieved context using the best available LLM.
        """
        # Build context string
        context = self._build_context(retrieved_chunks)
        if not context:
            return GenerationOutput(
                answer="Tidak ada konteks yang relevan untuk menjawab pertanyaan ini.",
                sources=[],
                confidence=0.0,
                method="none",
            )

        # Try Ollama first
        if self._is_ollama_available():
            try:
                return self._generate_ollama(query, context, retrieved_chunks)
            except Exception as e:
                print(f"[Generator] Ollama failed: {e}")

        # Try Groq second
        if self.groq_api_key:
            try:
                return self._generate_groq(query, context, retrieved_chunks)
            except Exception as e:
                print(f"[Generator] Groq failed: {e}")

        # Fallback to extractive
        return self._generate_extractive(query, retrieved_chunks)

    def _build_context(self, chunks: list[RetrievedChunk]) -> str:
        """Build context string from retrieved chunks."""
        parts = []
        for rc in chunks:
            parts.append(f"[{rc.chunk.doc_title}]\n{rc.chunk.content}")
        return "\n\n---\n\n".join(parts)

    def _generate_ollama(
        self,
        query: str,
        context: str,
        retrieved_chunks: list[RetrievedChunk],
    ) -> GenerationOutput:
        """Generate using Ollama local LLM."""
        user_prompt = f"""Konteks dokumen:
{context}

Pertanyaan: {query}

Jawablah pertanyaan di atas berdasarkan konteks dokumen yang diberikan."""

        payload = {
            "model": self.ollama_model,
            "prompt": f"{SYSTEM_PROMPT}\n\n{user_prompt}",
            "stream": False,
            "options": {
                "temperature": TEMPERATURE,
                "num_predict": MAX_TOKENS,
            },
        }

        with httpx.Client(timeout=60.0) as client:
            resp = client.post(f"{self.ollama_host}/api/generate", json=payload)
            resp.raise_for_status()
            data = resp.json()
            answer = data.get("response", "").strip()

        confidence = self._compute_confidence(retrieved_chunks)
        sources = self._build_sources(retrieved_chunks)

        return GenerationOutput(
            answer=answer,
            sources=sources,
            confidence=confidence,
            method="ollama",
        )

    def _generate_groq(
        self,
        query: str,
        context: str,
        retrieved_chunks: list[RetrievedChunk],
    ) -> GenerationOutput:
        """Generate using Groq API."""
        headers = {
            "Authorization": f"Bearer {self.groq_api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": DEFAULT_GROQ_MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"""Konteks dokumen:
{context}

Pertanyaan: {query}

Jawablah pertanyaan di atas berdasarkan konteks dokumen yang diberikan."""
                },
            ],
            "temperature": TEMPERATURE,
            "max_tokens": MAX_TOKENS,
        }

        with httpx.Client(timeout=30.0) as client:
            resp = client.post(GROQ_API_URL, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
            answer = data["choices"][0]["message"]["content"].strip()

        confidence = self._compute_confidence(retrieved_chunks)
        sources = self._build_sources(retrieved_chunks)

        return GenerationOutput(
            answer=answer,
            sources=sources,
            confidence=confidence,
            method="groq",
        )

    def _generate_extractive(
        self,
        query: str,
        retrieved_chunks: list[RetrievedChunk],
    ) -> GenerationOutput:
        """
        Extractive fallback: pick the most relevant chunk and quote it directly.
        Used when no LLM is available.
        """
        if not retrieved_chunks:
            return GenerationOutput(
                answer="Tidak ada konteks yang relevan untuk menjawab pertanyaan ini.",
                sources=[],
                confidence=0.0,
                method="extractive",
            )

        best = max(retrieved_chunks, key=lambda r: r.relevance_score)
        answer = (
            f"Berdasarkan dokumen \"{best.chunk.doc_title}\", "
            f"informasi yang paling relevan adalah:\n\n"
            f"> {best.chunk.content[:500]}"
            + ("..." if len(best.chunk.content) > 500 else "")
        )

        confidence = best.relevance_score
        sources = self._build_sources(retrieved_chunks)

        return GenerationOutput(
            answer=answer,
            sources=sources,
            confidence=confidence,
            method="extractive",
        )

    def _is_ollama_available(self) -> bool:
        """Check if Ollama server is running."""
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.get(f"{self.ollama_host}/api/tags")
                return resp.status_code == 200
        except Exception:
            return False

    def _compute_confidence(self, chunks: list[RetrievedChunk]) -> float:
        """Compute confidence as average similarity score of retrieved chunks."""
        if not chunks:
            return 0.0
        return sum(r.relevance_score for r in chunks) / len(chunks)

    def _build_sources(self, chunks: list[RetrievedChunk]) -> list[Source]:
        """Build source list from retrieved chunks."""
        seen = {}
        for rc in chunks:
            doc_id = rc.chunk.doc_id
            if doc_id not in seen:
                seen[doc_id] = Source(
                    doc_id=doc_id,
                    title=rc.chunk.doc_title,
                    chunk_content=rc.chunk.content[:300],
                    relevance=rc.relevance_score,
                )
        return list(seen.values())
