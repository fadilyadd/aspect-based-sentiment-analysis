# Arsitektur Sistem RAG Knowledge Base Q&A

## Overview Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         RAG KNOWLEDGE BASE Q&A                              │
│                    Sistem Tanya Jawab Berbasis RAG                           │
│                        Author: Fadil Iyad Rofid                              │
└─────────────────────────────────────────────────────────────────────────────┘

═══════════════════════════════════════════════════════════════════════════════
                         INGESTION PIPELINE
═══════════════════════════════════════════════════════════════════════════════

  ┌──────────────┐     ┌──────────────────┐     ┌─────────────────────┐
  │  Dokumen    │     │  DocumentLoader   │     │   DocumentChunker   │
  │  (.txt/md/  │────▶│  (PyMuPDF/docx)  │────▶│  (512 char chunks, │────┐
  │   .pdf/     │     │                   │     │   50 overlap)       │    │
  │   .docx)    │     └──────────────────┘     └─────────────────────┘    │
  └──────────────┘                                                          │
                                                                         │
  ┌──────────────┐     ┌──────────────────┐     ┌─────────────────────┐    │
  │  ChromaDB    │◀────│    Embedder       │◀────│ SentenceTransformer │    │
  │  (persistent │     │  (SBERT/TF-IDF)   │     │  all-MiniLM-L6-v2  │    │
  │   storage)   │     │  384-dim vectors  │     │  (cached)          │    │
  └──────────────┘     └──────────────────┘     └─────────────────────┘    │
       persist                                                           │
   models/chroma_db/                                                      │
                                                                         │
  ┌─────────────────────────────────────────────────────────────────────┘
  │
  ▼
═══════════════════════════════════════════════════════════════════════════════
                         QUERY PIPELINE
═══════════════════════════════════════════════════════════════════════════════

  ┌──────────────┐     ┌──────────────────┐     ┌─────────────────────┐
  │  Pertanyaan  │     │    Retriever      │     │     Generator       │
  │  User       │────▶│  ChromaDB search  │────▶│  (3-tier fallback)  │
  │  (Natural   │     │  Top-K + threshold│     │                     │
  │   Language) │     └──────────────────┘     │  ① Ollama (local)   │
  └──────────────┘                              │  ② Groq API (cloud) │
                                                  │  ③ Extractive       │
                                                  └─────────────────────┘
                                                            │
                                                            ▼
                                                    ┌─────────────────────┐
                                                    │    QAOutput          │
                                                    │  • answer            │
                                                    │  • sources           │
                                                    │  • confidence        │
                                                    │  • latency_ms        │
                                                    └─────────────────────┘

═══════════════════════════════════════════════════════════════════════════════
                         COMPONENT DETAILS
═══════════════════════════════════════════════════════════════════════════════

┌─────────────────────────────────────────────────────────────────────────┐
│ DocumentLoader                                                           │
│ ├─ .txt / .md  → read_text()                                           │
│ ├─ .pdf         → PyMuPDF (fitz)                                        │
│ └─ .docx        → python-docx                                           │
├─────────────────────────────────────────────────────────────────────────┤
│ DocumentChunker                                                         │
│ ├─ Strategy: RecursiveCharacterTextSplitter                            │
│ ├─ chunk_size: 512 chars (configurable)                                 │
│ ├─ chunk_overlap: 50 chars (configurable)                               │
│ └─ Output: list[Chunk] with doc_id, title, chunk_index metadata         │
├─────────────────────────────────────────────────────────────────────────┤
│ Embedder                                                                │
│ ├─ Primary: sentence-transformers/all-MiniLM-L6-v2 (384-dim)           │
│ ├─ Fallback: sklearn TfidfVectorizer (ngram 1-2, max_features 256)     │
│ ├─ Normalization: L2-normalized (cosine similarity)                     │
│ └─ Cache: HuggingFace cache at ~/.cache/huggingface/                    │
├─────────────────────────────────────────────────────────────────────────┤
│ VectorStore (ChromaDB)                                                  │
│ ├─ Client: chromadb.PersistentClient (persist_directory)                │
│ ├─ Collection: "knowledge_base" (configurable)                          │
│ ├─ Index: L2 distance, cosine via 1/(1+dist)                           │
│ ├─ CRUD: add_chunks(), search(), count(), clear()                      │
│ └─ Persistence: auto-save on every add operation                        │
├─────────────────────────────────────────────────────────────────────────┤
│ Generator (3-tier fallback)                                             │
│ ├─ Tier 1: Ollama (http://localhost:11434, llama3.2:3b)                │
│ ├─ Tier 2: Groq API (llama-3.3-70b-versatile)                          │
│ ├─ Tier 3: Extractive (TF-IDF quote most relevant chunk)               │
│ └─ System prompt: Bahasa Indonesia, grounded-answer rules                │
└─────────────────────────────────────────────────────────────────────────┘

═══════════════════════════════════════════════════════════════════════════════
                         DATA FLOW — ASK QUERY
═══════════════════════════════════════════════════════════════════════════════

  User asks:
  "Berapa hari hak cuti tahunan karyawan?"

       │
       ▼
  ┌─────────────┐
  │   embed()   │  "Berapa hari..." → [0.23, -0.45, 0.12, ...]  (384-dim)
  └─────────────┘
       │
       ▼
  ┌─────────────────────┐
  │ ChromaDB similarity │  Top-5 by cosine similarity
  │       search         │  Filter: similarity >= 0.3
  └─────────────────────┘
       │
       ▼
  ┌─────────────────────────┐
  │   Retrieved Chunks:     │
  │  1. [policy_cuti] 0.87  │
  │  2. [policy_cuti] 0.65  │
  │  3. [remote_work] 0.34  │
  └─────────────────────────┘
       │
       ▼
  ┌─────────────────────┐
  │     Generator       │
  │  Build context from │
  │  retrieved chunks   │
  └─────────────────────┘
       │
       ▼
  ┌──────────────────────────────────────────────────┐
  │  LLM prompt:                                     │
  │  SYSTEM: Jawab dari konteks, Bahasa Indonesia...  │
  │  USER: Konteks: [policy_cuti chunks...]          │
  │        Pertanyaan: Berapa hari cuti tahunan?      │
  └──────────────────────────────────────────────────┘
       │
       ▼
  ┌──────────────────────────────────────────────────┐
  │  Answer:                                         │
  │  "Setiap karyawan tetap berhak atas cuti tahunan  │
  │   sebanyak 12 (dua belas) hari kerja dalam       │
  │   1 tahun kalender."                             │
  │                                                  │
  │  Sources:                                        │
  │  • Kebijakan Cuti Tahunan (0.87)                 │
  │  • Kebijakan Kerja Remote (0.34)                 │
  │                                                  │
  │  confidence: 0.87 | method: ollama | 1240ms      │
  └──────────────────────────────────────────────────┘

═══════════════════════════════════════════════════════════════════════════════
                         DELIVERY INTERFACES
═══════════════════════════════════════════════════════════════════════════════

  ┌──────────┐     ┌────────────┐     ┌──────────┐     ┌──────────────┐
  │ demo.py  │     │ FastAPI    │     │ Typer    │     │ Python SDK   │
  │ (script) │     │ (REST API) │     │ CLI      │     │ (importable) │
  └──────────┘     └────────────┘     └──────────┘     └──────────────┘
       │                │                  │                   │
       │                ▼                  │                   │
       │         POST /ask ────────────────┼───────────────────┤
       │         GET /health              │                   │
       │         POST /ingest              │                   │
       │                                  │                   │
       └──────────────────────────────────┴───────────────────┘
                                          │
                                     All return QAOutput

═══════════════════════════════════════════════════════════════════════════════
                         FILE LAYOUT
═══════════════════════════════════════════════════════════════════════════════

  01-rag-knowledge-base-qa/
  ├── src/
  │   ├── config.py          # Konstanta, paths, system prompt
  │   ├── pipeline.py        # KnowledgeBaseQA orchestrator
  │   ├── types.py           # Chunk, RetrievedChunk, Source, QAOutput
  │   ├── document_loader.py  # Load txt/md/pdf/docx → dict
  │   ├── chunker.py         # Recursive chunking
  │   ├── embedder.py        # SBERT / TF-IDF
  │   ├── vector_store.py    # ChromaDB client
  │   ├── retriever.py       # Top-K + threshold
  │   └── generator.py       # Ollama / Groq / Extractive
  ├── api/main.py            # FastAPI /ask, /health, /ingest
  ├── cli/main.py            # rag-cli ingest, ask, stats, benchmark
  ├── scripts/
  │   ├── ingest_documents.py # Standalone ingest
  │   └── benchmark.py        # Latency + quality benchmark
  ├── tests/                 # pytest test suite
  ├── data/documents/        # Source documents
  └── models/chroma_db/      # ChromaDB persist (gitignored)
```

## Configuration Flow

```
.env file
    │
    ▼
config.py (reads os.getenv)
    │
    ├── EMBEDDING_MODEL ──▶ Embedder
    ├── OLLAMA_HOST ──────▶ Generator._generate_ollama()
    ├── GROQ_API_KEY ─────▶ Generator._generate_groq()
    ├── CHUNK_SIZE ────────▶ DocumentChunker
    ├── TOP_K ─────────────▶ Retriever
    └── SIMILARITY_THRESHOLD ▶ Retriever filter
```

## Error Handling Strategy

| Error | Action |
|-------|--------|
| Ollama unreachable | Fallback to Groq API |
| Groq API key missing | Fallback to extractive |
| SBERT import error | Use TF-IDF embedder |
| ChromaDB init error | Print error, exit |
| Empty query | Return validation error (FastAPI) |
| No relevant chunks | Return "tidak dapat menemukan jawaban" |
