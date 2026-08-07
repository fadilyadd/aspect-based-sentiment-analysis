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
<!-- Ganti dengan GIF animasi demo sistem -->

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
│   ├── generator.py       # LLM generation (Ollama/Groq/extractive)
│   └── types.py           # Typed dataclasses
├── api/main.py            # FastAPI endpoints
├── cli/main.py            # Typer CLI
├── tests/                 # Test suite
├── scripts/              # Utility scripts
├── data/documents/        # Input dokumen
└── models/chroma_db/     # ChromaDB storage (gitignored)
```

## 📊 Contoh Output

```
Q: Berapa hari hak cuti tahunan karyawan?
A: Setiap karyawan tetap berhak atas cuti tahunan
   sebanyak 12 (dua belas) hari kerja dalam 1 tahun kalender.

Sources:
  • Kebijakan Cuti Tahunan Karyawan (relevance: 0.87)
  • Kebijakan Kerja Remote (relevance: 0.34)

[🟢 confidence: 0.87 | chunks: 4 | method: ollama | 1240ms]
```

## 🧪 Evaluasi Metrics

| Metric | Target | Description |
|--------|--------|-------------|
| R@3 | ≥ 0.80 | Recall@3 — apakah relevant doc masuk top-3 |
| P@3 | ≥ 0.70 | Precision@3 — proporsi relevant di top-3 |
| MRR@3 | ≥ 0.75 | Mean Reciprocal Rank |
| Avg Latency | < 2s | Total response time (retrieval + generation) |
| Chunk Precision | ≥ 0.85 | % chunks yang retrieved ternyata relevan |

Lihat `docs/evaluation_metrics.md` untuk detail lengkap.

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
