#!/usr/bin/env python3
"""
demo.py — Knowledge Base Q&A Demo
Run: python demo.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline import KnowledgeBaseQA
from src.config import SAMPLE_DOCUMENTS


SAMPLE_QUESTIONS = [
    "Berapa hari hak cuti tahunan karyawan?",
    "Bagaimana proses pengajuan cuti?",
    "Apa saja kriteria merge Pull Request?",
    "Berapa stipend internet untuk karyawan remote?",
    "Jam berapa daily standup dilakukan?",
    "Siapa saja prioritas code review?",
]


def print_result(question: str, result) -> None:
    """Pretty-print a single Q&A result."""
    sep = "─" * 58
    print(f"\n  {sep}")
    print(f"  Q: {question}")
    print(f"  {sep}")
    print(f"  A: {result.answer}")

    if result.sources:
        print(f"  Sources:")
        for s in result.sources[:3]:
            bar = "█" * int(s["relevance"] * 10)
            print(f"    • [{s['title']}]  relevance: {s['relevance']:.2f} {bar}")

    confidence_emoji = (
        "🟢" if result.confidence >= 0.7
        else "🟡" if result.confidence >= 0.4
        else "🔴"
    )
    print(
        f"  {confidence_emoji} [confidence: {result.confidence:.2f} | "
        f"chunks: {result.chunks_retrieved} | "
        f"method: {result.generation_method} | "
        f"{result.latency_ms}ms]"
    )


def main():
    print("=" * 60)
    print("  KNOWLEDGE BASE Q&A — Demo RAG Pipeline")
    print("  Sistem Tanya Jawab Berbasis RAG")
    print("  Author: Fadil Iyad Rofid")
    print("=" * 60)

    # ── 1. Initialize pipeline ──────────────────────────────────
    print("\n[1] Initializing RAG pipeline...")
    groq_key = None  # Set GROQ_API_KEY env var to use cloud LLM
    qa = KnowledgeBaseQA(groq_api_key=groq_key)

    # ── 2. Load documents ────────────────────────────────────────
    print("\n[2] Loading & indexing documents...")
    n_chunks = qa.load_documents(SAMPLE_DOCUMENTS)
    print(f"    ✓ Indexed {len(SAMPLE_DOCUMENTS)} documents → {n_chunks} chunks")
    print(f"    • Embedding: all-MiniLM-L6-v2 (384-dim)")

    # ── 3. Run Q&A ──────────────────────────────────────────────
    print("\n[3] Running Q&A sessions...")
    for question in SAMPLE_QUESTIONS:
        result = qa.ask(question)
        print_result(question, result)

    # ── 4. Summary ───────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print(f"  Total chunks indexed: {len(qa)}")
    print(f"  Questions answered:   {len(SAMPLE_QUESTIONS)}")
    print(f"\n  Next steps:")
    print(f"  • Run 'uvicorn api.main:app --reload --port 8000'")
    print(f"  • Visit http://localhost:8000/docs for API docs")
    print(f"  • Run 'rag-cli ingest' to load your own documents")
    print(f"  • See docs/evaluation_metrics.md for benchmarks")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
