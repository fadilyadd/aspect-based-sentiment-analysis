"""
cli/main.py — Typer CLI for Knowledge Base Q&A.
Run: rag-cli --help
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import typer
from typing import Optional

from src.pipeline import KnowledgeBaseQA
from src.config import SAMPLE_DOCUMENTS
from src.document_loader import DocumentLoader

app = typer.Typer(
    name="rag-cli",
    help="CLI untuk Knowledge Base Q&A berbasis RAG",
    add_completion=False,
)


@app.command()
def ingest(
    directory: str = "data/documents",
    verbose: bool = False,
):
    """
    Ingest dokumen dari direktori ke ChromaDB.

    Contoh:
        rag-cli ingest
        rag-cli ingest --directory data/documents --verbose
    """
    typer.echo(f"[1/2] Memuat dokumen dari: {directory}")

    loader = DocumentLoader()
    documents = list(loader.load_directory(directory))

    if not documents:
        typer.echo(f"[!] Tidak ada dokumen ditemukan di {directory}", err=True)
        raise typer.Exit(code=1)

    typer.echo(f"[2/2] Indexing {len(documents)} dokumen ke ChromaDB...")
    qa = KnowledgeBaseQA()
    n_chunks = qa.load_documents(documents)

    typer.secho(
        f"✓ Berhasil! {len(documents)} dokumen → {n_chunks} chunks",
        fg=typer.colors.GREEN,
        bold=True,
    )


@app.command()
def ask(
    question: str = typer.Argument(..., help="Pertanyaan dalam bahasa natural"),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Jumlah chunk yang di-retrieve"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Tampilkan detail retrieval"),
):
    """
    Ajukan pertanyaan ke knowledge base.

    Contoh:
        rag-cli ask "Berapa hari hak cuti tahunan?"
        rag-cli ask "Apa kriteria merge PR?" --top-k 3 --verbose
    """
    qa = KnowledgeBaseQA()
    n_chunks = qa.load_documents(SAMPLE_DOCUMENTS)
    typer.echo(f"[Loaded {n_chunks} chunks from {len(SAMPLE_DOCUMENTS)} documents]\n")

    typer.secho(f"Q: {question}", fg=typer.colors.CYAN, bold=True)
    result = qa.ask(question, top_k=top_k)

    typer.secho(f"\nA: {result.answer}", fg=typer.colors.WHITE)

    if result.sources:
        typer.echo(f"\nSources:")
        for s in result.sources[:3]:
            bar = "█" * int(s["relevance"] * 10)
            typer.echo(
                f"  • [{s['title']}]  relevance: {s['relevance']:.2f} {bar}"
            )

    confidence_color = (
        typer.colors.GREEN if result.confidence >= 0.7
        else typer.colors.YELLOW if result.confidence >= 0.4
        else typer.colors.RED
    )
    typer.echo(
        f"\n[{typer.style(f'confidence: {result.confidence:.2f}', fg=confidence_color)} | "
        f"chunks: {result.chunks_retrieved} | "
        f"method: {result.generation_method} | "
        f"{result.latency_ms}ms]"
    )

    if verbose:
        typer.echo(f"\n[DEBUG] Retrieval method: {result.retrieval_method}")
        typer.echo(f"[DEBUG] Processed at: {result.processed_at}")


@app.command()
def stats():
    """
    Tampilkan statistik knowledge base.

    Contoh:
        rag-cli stats
    """
    qa = KnowledgeBaseQA()
    qa.load_documents(SAMPLE_DOCUMENTS)

    typer.secho("\n📊 Knowledge Base Statistics", bold=True, fg=typer.colors.MAGENTA)
    typer.echo(f"  Documents:  {len(SAMPLE_DOCUMENTS)}")
    typer.echo(f"  Chunks:     {len(qa)}")
    typer.echo(f"  Embedder:   all-MiniLM-L6-v2 (384-dim)")
    typer.echo(f"  Vector DB:  ChromaDB")
    typer.echo(f"  Chunk size: 512 chars (overlap: 50)")


@app.command()
def benchmark(
    questions_file: Optional[str] = typer.Option(
        None, "--file", "-f", help="File JSON dengan pertanyaan benchmark"
    ),
):
    """
    Jalankan benchmark latency & retrieval quality.

    Contoh:
        rag-cli benchmark
        rag-cli benchmark --file benchmark_questions.json
    """
    import time

    typer.secho("\n⚡ Running Benchmark...", bold=True, fg=typer.colors.YELLOW)

    questions = [
        "Berapa hari hak cuti tahunan karyawan?",
        "Bagaimana proses pengajuan cuti?",
        "Apa saja kriteria merge Pull Request?",
        "Berapa stipend internet untuk karyawan remote?",
        "Jam berapa daily standup dilakukan?",
    ]

    qa = KnowledgeBaseQA()
    qa.load_documents(SAMPLE_DOCUMENTS)

    latencies = []
    for q in questions:
        result = qa.ask(q)
        latencies.append(result.latency_ms)
        typer.echo(f"  ✓ {q[:50]}... ({result.latency_ms}ms, conf={result.confidence:.2f})")

    import statistics

    typer.secho("\n📈 Benchmark Results", bold=True, fg=typer.colors.GREEN)
    typer.echo(f"  Questions:       {len(questions)}")
    typer.echo(f"  Mean latency:    {statistics.mean(latencies):.1f}ms")
    typer.echo(f"  Median latency:  {statistics.median(latencies):.1f}ms")
    typer.echo(f"  Min latency:     {min(latencies)}ms")
    typer.echo(f"  Max latency:     {max(latencies)}ms")


if __name__ == "__main__":
    app()
