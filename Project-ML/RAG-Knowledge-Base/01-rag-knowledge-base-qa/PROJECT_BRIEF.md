# PROJECT BRIEF — Sistem Tanya Jawab Knowledge Base Berbasis RAG
**Proyek:** `01-rag-knowledge-base-qa`
**Author:** Fadil Iyad Rofid
**Bahasa:** Bahasa Indonesia (seluruh dokumentasi dan kode)
**Target Platform:** Windows / Linux (Python 3.11+)
**Last Updated:** 2026-08-04

---

## 1. Gambaran Proyek (Project Overview)

**Nama Proyek:** Sistem Tanya Jawab Knowledge Base Berbasis RAG
**Nama Repo:** `01-rag-knowledge-base-qa`
**Tagline:** "Tanya dokumen internal pakai bahasa natural → jawaban akurat dengan sumber terverifikasi."

Proyek ini membangun sistem **Retrieval-Augmented Generation (RAG)** end-to-end yang memungkinkan pengguna bertanya dalam bahasa natural terhadap kumpulan dokumen internal (kebijakan HR, panduan engineering, SOP operasional). Sistem mengembalikan jawaban factual berbasis konteks yang disertai referensi sumber dokumen asli.

### Latar Belakang Masalah
- Karyawan menghabiskan waktu berlebihan mencari informasi di dokumen internal yang tersebar (PDF, Word, spreadsheet).
- Pencarian keyword sederhana tidak menangkap semantik pertanyaan pengguna.
- Jawaban LLM tanpa grounding sering menghasilkan hallucination dan tidak dapat diverifikasi.

### Solusi yang Ditawarkan
- **Retrieval yang presisi** → ChromaDB mencari chunk dokumen paling relevan berdasarkan embedding semantik.
- **Generation yang grounded** → Jawaban dibangun dari konteks yang retrieved, bukan dari memori model.
- **Transparansi penuh** → Setiap jawaban disertai daftar sumber, skor relevance, dan confidence score.
- **Offline-first** → Bisa berjalan sepenuhnya offline dengan Ollama + embedding lokal.

---

## 2. Tech Stack

| Layer | Teknologi | Detail |
|-------|-----------|--------|
| **Orchestration Framework** | LangChain (v0.3.x) | LLMChain, RetrievalQA, Chroma wrapper, document loaders |
| **Vector Database** | ChromaDB (v0.5.x) | Persistent collection, cosine similarity search |
| **Embeddings** | `sentence-transformers` (`all-MiniLM-L6-v2`) | 384-dim, 16-layer transformer; fallback: TF-IDF |
| **LLM (Local)** | Ollama (`llama3.2:3b` atau `mistral:7b`) | inference server `localhost:11434`; GPU/CPU |
| **LLM (Cloud, alternatif)** | Groq API (`llama-3.3-70b-versatile`) | API key via `.env` |
| **Language** | Python 3.11+ | type hints, dataclasses, asyncio-ready |
| **API Layer** | FastAPI + Uvicorn | endpoints `/ask`, `/ingest`, `/health` |
| **CLI Tool** | Click / Typer | command-line interface untuk ingest & query |
| **Testing** | pytest + pytest-asyncio | unit tests per modul + integration tests |
| **Containerization** | Docker + Docker Compose | seluruh stack dalam container |

---

## 3. Fitur

### Core Features
1. **Ingest Dokumen** — Load & chunk dokumen dari folder `data/documents/` (txt, md, pdf via PyMuPDF, docx via python-docx). Output: ChromaDB collection ter-persist di `models/chroma_db/`.
2. **Semantic Search** — Query embedding → ChromaDB cosine similarity search → return top-K chunks. Threshold minimum relevance configurable.
3. **RAG Answer Generation** — RetrievalQA chain: retrieved chunks → prompt → LLM → jawaban + sources. System prompt dalam Bahasa Indonesia.
4. **Confidence Scoring** — Rata-rata similarity score dari retrieved chunks sebagai proxy confidence. Warna terminal (hijau/kuning/merah) berdasarkan threshold.
5. **Source Tracking** — Setiap jawaban menyertakan list `sources` berisi `doc_id`, `title`, `chunk_content`, `relevance_score`.
6. **Offline Mode** — Jika `OLLAMA_HOST` atau `GROQ_API_KEY` tidak tersedia, sistem downgrade ke TF-IDF extractive answering (scikit-learn).

### API Features
7. **POST `/ask`** — Body: `{"query": "...", "top_k": 5}`. Returns: answer, sources, confidence, latency_ms.
8. **POST `/ingest`** — Re-ingest dokumen dari folder `data/documents/`. Returns: jumlah chunks indexed.
9. **GET `/health`** — Health check: status, versi, jumlah chunks, embedding model, LLM status.
10. **GET `/` (root)** — Metadata endpoint: versi, sample questions, endpoint docs link.

### DevOps Features
11. **Hot Reload** — Uvicorn `--reload` untuk development.
12. **Persistent ChromaDB** — Vector store di-disk, tidak perlu re-index setiap restart.
13. **Structured Logging** — `structlog` untuk log terstruktur (JSON + pretty-print).
14. **Config via .env** — `OLLAMA_HOST`, `OLLAMA_MODEL`, `GROQ_API_KEY`, `EMBEDDING_MODEL`, `CHROMA_PERSIST_DIR`.

---

## 4. Struktur Direktori Proyek

```
01-rag-knowledge-base-qa/
├── PROJECT_BRIEF.md              # Dokumen brief ini
├── README.md                     # README utama dengan badges
├── SPEC.md                       # Spesifikasi teknis detil
├── requirements.txt              # Python dependencies (pin version)
├── requirements-dev.txt           # Dev dependencies (pytest, black, ruff, mypy)
├── .env.example                  # Template variabel lingkungan
├── .gitignore
├── Dockerfile
├── docker-compose.yml
│
├── src/                          # Source code utama
│   ├── __init__.py
│   ├── config.py                 # Konstanta, paths, system prompt, sample docs
│   ├── pipeline.py               # Orchestrator: KnowledgeBaseQA class
│   ├── document_loader.py         # Load txt/md/pdf/docx → list[Document]
│   ├── chunker.py                # Text → overlapping chunks (RecursiveCharacter)
│   ├── embedder.py                # Sentence embeddings (SBERT / TF-IDF fallback)
│   ├── vector_store.py            # ChromaDB client + CRUD operations
│   ├── retriever.py              # Top-K retrieval logic
│   ├── generator.py              # LLM generation (Ollama / Groq / extractive)
│   ├── reranker.py               # [Next Step] Cross-encoder reranking
│   └── types.py                   # Typed dataclasses (Chunk, QAOutput, etc.)
│
├── api/                          # FastAPI application
│   ├── __init__.py
│   └── main.py                   # FastAPI app, routes, middleware
│
├── cli/                          # CLI tools
│   ├── __init__.py
│   └── main.py                   # Typer CLI: ingest, ask, benchmark
│
├── tests/                        # Test suite
│   ├── __init__.py
│   ├── conftest.py               # pytest fixtures
│   ├── test_chunker.py
│   ├── test_embedder.py
│   ├── test_retriever.py
│   ├── test_pipeline.py
│   └── test_api.py               # HTTP integration tests
│
├── scripts/                      # Utility scripts
│   ├── ingest_documents.py       # Standalone ingest script
│   ├── benchmark.py              # Latency & accuracy benchmarks
│   └── export_metrics.py         # Export metrics ke JSON/CSV
│
├── data/                         # Input data
│   └── documents/                 # Tempat dokumen sumber (txt, md, pdf, docx)
│       ├── sample_hr_policy.txt
│       ├── sample_code_review.md
│       └── sample_remote_work.md
│
├── models/                       # Output model artifacts
│   └── chroma_db/               # ChromaDB persistent storage (gitignored)
│
└── docs/                         # Dokumentasi tambahan
    └── architecture.md          # Diagram arsitektur (ASCII/mermaid)
```

---

## 5. Rencana Implementasi (8 Fase)

### Fase 1 — Setup Proyek & Fondasi
**Durasi:** 1–2 hari | **Deliverable:** Struktur direktori, venv, `.env`, `requirements.txt`, `.gitignore`

- Buat struktur direktori sesuai tree di atas.
- Setup Python venv: `python -m venv .venv && .venv/Scripts/pip install -r requirements.txt`
- Buat `.env.example` dengan variabel: `OLLAMA_HOST`, `OLLAMA_MODEL`, `GROQ_API_KEY`, `EMBEDDING_MODEL`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`
- Buat `.gitignore` (exclude `.venv/`, `models/chroma_db/`, `.env`, `__pycache__/`, `*.pyc`, `.ipynb_checkpoints/`, `*.egg-info/`)
- Buat `requirements.txt` dengan versi pinned (lihat Section 7).
- Initialize Git: `git init && git add . && git commit -m "Initial commit: project structure"`
- Verifikasi: `python -c "import langchain, chromadb; print('OK')"`

### Fase 2 — Document Loading & Chunking
**Durasi:** 1–2 hari | **Deliverable:** `document_loader.py` + `chunker.py` + unit tests

- Implementasikan `DocumentLoader` class dengan support: `.txt`, `.md`, `.pdf` (PyMuPDF), `.docx` (python-docx).
- Langsung gunakan LangChain `PyPDFLoader`, `TextLoader`, `UnstructuredWordDocumentLoader` sebagai base, atau implementasi manual untuk kontrol penuh.
- Dokumen di-parse → metadata: `doc_id`, `title`, `source_file`, `category`.
- Implementasikan `DocumentChunker` (RecursiveCharacterTextSplitter dari LangChain atau custom):
  - `chunk_size`: 512 karakter (default, configurable)
  - `chunk_overlap`: 50 karakter (default)
  - Metadata propagasi: setiap chunk tahu doc_id, title, chunk_index, total_chunks.
- Output: `list[Chunk]` dataclass dengan fields `id`, `doc_id`, `doc_title`, `content`, `chunk_index`, `total_chunks`.
- **Unit test:** Verifikasi chunk count, overlap correctness, metadata propagation, special characters handling.

### Fase 3 — Embedding & Vector Store (ChromaDB)
**Durasi:** 1–2 hari | **Deliverable:** `embedder.py` + `vector_store.py` + unit tests

- **Embedder:**
  - Load `sentence-transformers/all-MiniLM-L6-v2` via `langchain_community.embeddings`.
  - Encode dengan `normalize_embeddings=True` (cosine similarity).
  - Fallback: `TfidfVectorizer` (scikit-learn) jika model SBERT gagal di-load.
  - Embedding dimension: 384.
- **Vector Store:**
  - ChromaDB client dengan `persist_directory="models/chroma_db/"`.
  - LangChain `Chroma` vectorstore wrapper atau direct ChromaDB Python client.
  - Collection: `knowledge_base` (bisa di-configure).
  - Fungsi: `add_chunks(chunks)`, `search(query_embedding, k)`, `save()`, `load()`, `count()`.
  - Metrik: embedding latency, index size.
- **Unit test:** Embedder output shape, ChromaDB CRUD operations, persistence.

### Fase 4 — Retrieval & Generation Pipeline
**Durasi:** 2–3 hari | **Deliverable:** `retriever.py` + `generator.py` + `pipeline.py` + integration tests

- **Retriever:**
  - Ambil query → embed → ChromaDB similarity search → return top-K chunks.
  - Filter: `similarity_threshold` (default 0.3). Chunk di bawah threshold di-drop.
  - Return: `list[RetrievedChunk]` dengan fields `chunk`, `relevance_score`.
- **Generator (3-tier fallback):**
  1. **Ollama (prioritas 1):** Connect ke `http://localhost:11434`, model `llama3.2:3b`. Prompt: system prompt Bahasa Indonesia + context chunks + user query. Stream=False untuk simplicity.
  2. **Groq API (prioritas 2):** Jika `GROQ_API_KEY` tersedia. Endpoint `https://api.groq.com/openai/v1/chat/completions`, model `llama-3.3-70b-versatile`.
  3. **Extractive (prioritas 3 — offline fallback):** TF-IDF extractive answering. Cari term yang paling relevant di retrieved chunks, rangkum secara manual.
- **Pipeline Orchestrator (`KnowledgeBaseQA`):**
  - Method: `load_documents(documents)`, `load_from_disk()`, `save_to_disk()`, `ask(query, top_k)`.
  - Return: `QAOutput` dataclass dengan `answer`, `sources`, `confidence`, `retrieval_method`, `generation_method`, `chunks_retrieved`, `latency_ms`, `processed_at`.
  - Logging di setiap step: "Chunking N docs → M chunks", "Retrieving top-K", "Generating with method=X".
- **System Prompt (Bahasa Indonesia):**
  ```
  Kamu adalah asisten Q&A yang membantu. Jawab berdasarkan konteks yang diberikan.
  Aturan: (1) Jawab dari konteks, (2) Sebutkan sumber dokumen, (3) Jika tidak ada konteks, jujur.
  ```

### Fase 5 — FastAPI & CLI
**Durasi:** 1–2 hari | **Deliverable:** `api/main.py` + `cli/main.py` + integration tests

- **FastAPI (`api/main.py`):**
  - Lazy initialization: pipeline di-create saat first request.
  - `POST /ask` — Body `AskRequest(query, top_k)`, return `QAOutput` as JSON.
  - `POST /ingest` — Trigger re-ingest dari `data/documents/`. Return `{"status", "chunks_indexed"}`.
  - `GET /health` — Status, version, chunks indexed, embedding model, LLM connection status.
  - `GET /` — Metadata, sample questions list.
  - CORS middleware untuk development.
  - Structured logging via `structlog`.
- **CLI (`cli/main.py`, Typer):**
  - `rag-cli ingest` — Ingest semua dokumen di `data/documents/`.
  - `rag-cli ask "pertanyaan"` — Tanya via CLI, print answer + sources.
  - `rag-cli stats` — Tampilkan jumlah docs, chunks, model info.
  - `rag-cli benchmark` — Run benchmark suite.

### Fase 6 — Testing & Evaluasi
**Durasi:** 1–2 hari | **Deliverable:** `tests/` + evaluasi metrics

- **Unit Tests (pytest):**
  - `test_chunker.py` — Chunk boundary, overlap, metadata, edge cases (empty doc, single paragraph, very long doc).
  - `test_embedder.py` — Output shape, consistency (same text → same vector), fallback behavior.
  - `test_retriever.py` — Top-K ordering, threshold filtering, empty query handling.
  - `test_pipeline.py` — End-to-end: load → ask → assert answer non-empty.
  - `test_api.py` — HTTP tests: `/health`, `/ask`, `/ingest` via `TestClient`.

- **Evaluasi Metrics (lihat Section 10):**
  - Precision@K, Recall@K, MRR@K (synthetic ground truth).
  - Latency breakdown: embedding time, retrieval time, generation time.
  - Chunk retrieval accuracy (berapa % retrieved chunks relevan secara manual).

### Fase 7 — Docker & Containerization
**Durasi:** 0.5–1 hari | **Deliverable:** `Dockerfile` + `docker-compose.yml`

- **Dockerfile:** Python 3.11-slim, copy requirements, install deps, copy src, set WORKDIR, expose port 8000, CMD uvicorn.
- **docker-compose.yml:**
  - `app` service: FastAPI + Uvicorn.
  - `ollama` service: Ollama server (mount model volume).
  - Volume untuk `models/chroma_db/` dan `data/documents/`.
- Test: `docker-compose up --build`, curl `http://localhost:8000/health`.

### Fase 8 — Dokumentasi & README
**Durasi:** 0.5–1 hari | **Deliverable:** `README.md` + `docs/architecture.md` + `SPEC.md`

- `README.md` lengkap dengan badges (GitHub Actions, Python version, License, Last commit).
- `docs/architecture.md` — Arsitektur diagram (Mermaid atau ASCII), data flow, component descriptions.
- `SPEC.md` — Spesifikasi teknis lengkap (API spec, config options, CLI commands).
- Update `PROJECT_BRIEF.md` dengan status completion per fase.

---

## 6. README.md Template

```markdown
# 🤖 Sistem Tanya Jawab Knowledge Base Berbasis RAG

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![LangChain](https://img.shields.io/badge/LangChain-0.3.x-orange.svg)](https://python.langchain.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5.x-purple.svg)](https://www.trychroma.com/)
[![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-red.svg)](https://ollama.com/)
[![Last Commit](https://img.shields.io/github/last-commit/fadiliyadr/01-rag-knowledge-base-qa/main.svg)](https://github.com/fadiliyadr/01-rag-knowledge-base-qa/commits/main)

> **Bahasa:** Tanya dokumen internal pakai bahasa natural → jawaban akurat dengan sumber terverifikasi.
> Powered by Retrieval-Augmented Generation (RAG) dengan LangChain + ChromaDB + Ollama.

## 🎬 Demo

![Demo GIF Placeholder]
<!-- Ganti dengan GIF animasi demo sistem (opsional: gunakan asciinema atau termrec) -->

## 📌 Fitur Utama

| Fitur | Deskripsi |
|-------|-----------|
| 🔍 **Semantic Search** | Pencarian berdasarkan makna, bukan keyword |
| 🤖 **RAG Pipeline** | Jawaban diground dari konteks dokumen |
| 📄 **Multi-Format** | Support TXT, MD, PDF, DOCX |
| 🌐 **Bahasa Indonesia** | System prompt & UI dalam Bahasa Indonesia |
| 🔄 **Offline Mode** | Berjalan tanpa internet (Ollama lokal) |
| ⚡ **API REST** | FastAPI endpoints untuk integrasi |
| 📊 **Source Tracking** | Setiap jawaban disertai sumber & relevance score |

## 🛠️ Tech Stack

| Layer | Teknologi |
|-------|-----------|
| Framework | LangChain v0.3.x |
| Vector DB | ChromaDB v0.5.x |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384-dim) |
| LLM (Local) | Ollama + `llama3.2:3b` |
| LLM (Cloud) | Groq API + `llama-3.3-70b-versatile` |
| API | FastAPI + Uvicorn |
| CLI | Typer |
| Testing | pytest |

## 🚀 Instalasi

```bash
# 1. Clone repository
git clone https://github.com/fadiliyadr/01-rag-knowledge-base-qa.git
cd 01-rag-knowledge-base-qa

# 2. Buat virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS

# 3. Install dependencies
pip install -r requirements.txt

# 4. Setup environment
cp .env.example .env
# Edit .env — set OLLAMA_HOST atau GROQ_API_KEY

# 5. Install Ollama (jika belum ada)
# https://ollama.com/download
ollama pull llama3.2:3b

# 6. Jalankan Ollama server
ollama serve

# 7. (Opsional) Ingest dokumen contoh
python scripts/ingest_documents.py

# 8. Run demo
python demo.py
```

## 💡 Penggunaan

### Demo Interaktif
```bash
python demo.py
```

### API Server
```bash
uvicorn api.main:app --reload --port 8000
# Buka http://localhost:8000/docs
```

### CLI
```bash
# Ingest dokumen
rag-cli ingest

# Tanya via CLI
rag-cli ask "Berapa hari hak cuti tahunan karyawan?"

# Statistik
rag-cli stats

# Benchmark
rag-cli benchmark
```

### Python API
```python
from src.pipeline import KnowledgeBaseQA
from src.config import SAMPLE_DOCUMENTS

qa = KnowledgeBaseQA()
qa.load_documents(SAMPLE_DOCUMENTS)

result = qa.ask("Apa kebijakan kerja remote?")
print(result.answer)
for s in result.sources:
    print(f"  • {s['title']} (relevance: {s['relevance']:.2f})")
```

### cURL
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "Berapa hari hak cuti tahunan?", "top_k": 5}'
```

## 📂 Struktur Proyek

```
01-rag-knowledge-base-qa/
├── src/                   # Core RAG pipeline
│   ├── config.py          # Konstanta & sample dokumen
│   ├── pipeline.py        # KnowledgeBaseQA orchestrator
│   ├── chunker.py         # Document chunking
│   ├── embedder.py        # Sentence embeddings
│   ├── vector_store.py    # ChromaDB client
│   ├── retriever.py       # Top-K retrieval
│   └── generator.py       # LLM generation (Ollama/Groq/extractive)
├── api/main.py            # FastAPI endpoints
├── cli/main.py            # Typer CLI
├── tests/                 # Test suite
├── scripts/               # Utility scripts
├── data/documents/        # Input dokumen
└── models/chroma_db/      # ChromaDB storage (gitignored)
```

## 📊 Contoh Output

```
Q: Berapa hari hak cuti tahunan karyawan?
A: Setiap karyawan tetap berhak atas cuti tahunan
   sebanyak 12 (dua belas) hari kerja dalam 1 tahun kalender.

Sources:
  • Kebijakan Cuti Tahunan Karyawan (relevance: 0.87)
  • Kebijakan Kerja Remote (relevance: 0.34)

[confidence: 0.87 | chunks: 4 | method: ollama | 1240ms]
```

## 🧪 Evaluasi Metrics

Lihat `docs/evaluation_metrics.md` untuk detail lengkap.

| Metric | Target | Description |
|--------|--------|-------------|
| R@3 | ≥ 0.80 | Recall@3 — apakah relevant doc masuk top-3 |
| P@3 | ≥ 0.70 | Precision@3 — proporsi relevant di top-3 |
| MRR@3 | ≥ 0.75 | Mean Reciprocal Rank |
| Avg Latency | < 2s | Total response time (retrieval + generation) |
| Chunk Precision | ≥ 0.85 | % chunks yang retrieved ternyata relevan |

## 🐳 Docker

```bash
# Build & run
docker-compose up --build

# API tersedia di http://localhost:8000/docs
```

## 🙏 Acknowledgments

- [LangChain](https://github.com/langchain-ai/langchain) — RAG orchestration framework
- [ChromaDB](https://github.com/chroma-core/chroma) — Open-source vector database
- [Ollama](https://ollama.com/) — Local LLM inference engine
- [sentence-transformers](https://github.com/UKPLab/sentence-transformers) — Sentence embeddings
- [Groq](https://console.groq.com/) — Cloud LLM inference API
```

---

## 7. requirements.txt

```txt
# Core RAG Stack
langchain>=0.3.0
langchain-community>=0.3.0
langchain-core>=0.3.0
chromadb>=0.5.0

# Embeddings
sentence-transformers>=2.2.0

# LLM Clients
ollama>=0.1.0
httpx>=0.25.0

# Data processing
pandas>=2.0.0
numpy>=1.24.0

# Document parsing
pymupdf>=1.23.0
python-docx>=1.0.0

# API
fastapi>=0.109.0
uvicorn[standard]>=0.27.0
python-multipart>=0.0.6
pydantic>=2.0.0

# CLI
typer[all]>=0.12.0

# Logging
structlog>=24.0.0

# Utilities
tqdm>=4.66.0
python-dotenv>=1.0.0

# Testing
pytest>=7.4.0
pytest-asyncio>=0.23.0
httpx>=0.25.0
```

---

## 8. .gitignore

```gitignore
# Byte-compiled / optimized
__pycache__/
*.py[cod]
*$py.class
*.pyc

# Virtual environments
.venv/
venv/
env/
.env
.env.local
.env.*.local

# IDE
.vscode/
.idea/
*.swp
*.swo
*.swn

# Jupyter
.ipynb_checkpoints/
*.ipynb
!.ipynb_checkpoints/.gitkeep

# Distribution / packaging
dist/
build/
*.egg-info/
*.egg

# ChromaDB persistent storage (regenerate from code)
models/chroma_db/

# Logs
logs/
*.log

# OS
.DS_Store
Thumbs.db
desktop.ini

# Test
.pytest_cache/
.coverage
htmlcov/
*.cover

# Benchmark results
benchmark_results/
metrics_output/

# Downloaded models
models/*.bin
models/*.gguf
models/*.safetensors
!models/.gitkeep
```

---

## 9. demo.py Skeleton

```python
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
```

---

## 10. Evaluasi Metrics

### 10.1 Retrieval Metrics (Tanpa LLM)

| Metric | Formula | Target | Catatan |
|--------|---------|--------|---------|
| **Recall@K** | `|relevant_chunks_in_topK| / |total_relevant|` | ≥ 0.80 | Ground truth di-label manual |
| **Precision@K** | `|relevant_chunks_in_topK| / K` | ≥ 0.70 | |
| **MRR@K** | `1 / rank_of_first_relevant` rata-rata | ≥ 0.75 | |
| **NDCG@K** | Normalized DCG@K | ≥ 0.75 | Bobot posisi |
| **Chunk Precision** | % chunks retrieved yang benar-benar relevan | ≥ 0.85 | |

### 10.2 End-to-End Metrics (Dengan LLM)

| Metric | Target | Cara Ukur |
|--------|--------|-----------|
| **Answer Accuracy** | ≥ 80% (human eval) | 20 pertanyaan, label benar/salah oleh manusia |
| **Faithfulness** | ≥ 85% | % jawaban yang supportable oleh retrieved context |
| **Relevance** | ≥ 80% | Rata-rata rating 1-5 dari human evaluators |
| **Hallucination Rate** | < 5% | % jawaban yang tidak bisa di-ground ke context |

### 10.3 Performance Metrics

| Metric | Target | Threshold |
|--------|--------|-----------|
| **Embedding Latency** | < 200ms | Per 100 chunks |
| **Retrieval Latency** | < 100ms | Top-5 dari 500 chunks |
| **Total E2E Latency** | < 2s (Ollama), < 3s (Groq) | Inkl. network |
| **Throughput** | ≥ 10 QPS | Concurrent requests |
| **Memory Usage** | < 4 GB | Idle state (ChromaDB + SBERT + Ollama) |

### 10.4 Benchmark Script (`scripts/benchmark.py`)

```python
"""
scripts/benchmark.py
Run: python scripts/benchmark.py
Output: benchmark_results/YYYYMMDD_HHMMSS.json
"""
# Metrics logged:
# - per-question: retrieval_latency_ms, generation_latency_ms, total_latency_ms
# - aggregate: mean_latency, p50_latency, p95_latency, p99_latency
# - retrieval: recall@3, precision@3, mrr@3, ndcg@3
# - generation: answer_length, sources_count, confidence_avg
```

### 10.5 Evaluation Dataset

10 pertanyaan sintetis dengan ground-truth source:

```python
EVAL_DATASET = [
    {
        "query": "Berapa hari hak cuti tahunan karyawan tetap?",
        "relevant_docs": ["policy_cuti"],
        "expected_keywords": ["12 hari kerja", "dua belas"],
    },
    {
        "query": "Berapa lama waktu review Pull Request?",
        "relevant_docs": ["panduan_code_review"],
        "expected_keywords": ["24 jam kerja"],
    },
    # ... 8 more questions
]
```

---

## 11. Next Steps / Perbaikan Lanjutan

Setelah implementasi dasar selesai, prioritas perbaikan:

### Short-term (1-2 minggu)
1. **Hybrid Search** — Gabungkan dense retrieval (SBERT) + sparse retrieval (BM25) menggunakan Reciprocal Rank Fusion (RRF).
2. **Reranking** — Tambahkan cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) untuk re-ranking hasil retrieval sebelum generation. Estimated improvement: +10-15% Precision@5.
3. **Streaming Responses** — `StreamingLLM` di LangChain untuk streaming token-by-token jawaban.
4. **Web UI** — Gradio atau Streamlit interface untuk demo interaktif.

### Medium-term (1-2 bulan)
5. **Multi-query RAG** — Auto-generate 3-5 query variations dari pertanyaan user menggunakan LLM, lalu fusion hasil retrieval.
6. **Self-RAG** — Implementasi Self-RAG (yanagi121/pytorch_repository) untuk fact-checking output.
7. **Memory/Conversation History** — ConversationalRetrievalChain dengan chat history untuk follow-up questions.
8. **Document Upload API** — Endpoint `POST /upload` untuk upload dokumen baru via multipart form.
9. **Evaluation Framework** — Integrasi RAGAS metrics (faithfulness, answer_relevancy, context_precision) secara otomatis.
10. **Ollama Model Upgrade** — Upgrade dari `llama3.2:3b` ke `llama3.2:3b-instruct-fp16` atau `mistral:7b-instruct` untuk jawaban lebih berkualitas.

### Long-term (3+ bulan)
11. **Agentic RAG** — LangChain ReAct agent yang bisa decide kapan retrieve, kapan browse external, kapan answer.
12. **Multi-modal RAG** — Support dokumen gambar (OCR via EasyOCR/Tesseract) dan tabel (table-parser).
13. **Production Deployment** — Kubernetes deployment, Redis caching, load balancing, rate limiting.
14. **Monitoring & Observability** — OpenTelemetry traces, Prometheus metrics, Grafana dashboards.
15. **Fine-tuned Embedding** — Fine-tune `all-MiniLM-L6-v2` pada domain spesifik (korporat Indonesia) menggunakan sentence-transformers.

---

## 12. Catatan Teknis Penting

- **Ollama Default Port:** `localhost:11434`. Jika port berbeda, set `OLLAMA_HOST=http://custom:port`.
- **ChromaDB Persist:** Terletak di `models/chroma_db/`. Untuk reset: `rm -rf models/chroma_db/ && python scripts/ingest_documents.py`.
- **Embedding Cache:** SBERT model di-cache di `~/.cache/huggingface/`. Tidak perlu re-download.
- **Groq Rate Limit:** 30 requests/minute (free tier). Gunakan Ollama lokal untuk volume tinggi.
- **Windows Compatibility:** Semua path menggunakan `pathlib.Path` dan `/` separator di string — kompatibel Windows & Linux.
- **Python Version:** Di-test pada Python 3.11 (msys/git-bash). Pastikan `.venv` di-activate sebelum menjalankan script apa pun.

---

*PROJECT_BRIEF.md — Generated 2026-08-04 by Hermes Agent*
*Author: Fadil Iyad Rofid | Project: 01-rag-knowledge-base-qa*
