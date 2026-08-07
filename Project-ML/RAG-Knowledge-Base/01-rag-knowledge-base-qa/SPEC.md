# SPEC.md — Spesifikasi Teknis RAG Knowledge Base Q&A

## 1. Pendahuluan

Dokumen ini merupakan spesifikasi teknis lengkap untuk proyek **Sistem Tanya Jawab Knowledge Base Berbasis RAG** (`01-rag-knowledge-base-qa`). Dibaca bersama `PROJECT_BRIEF.md` dan `README.md`.

## 2. Kontrak API

### POST `/ask`

**Request:**
```json
{
  "query": "Berapa hari hak cuti tahunan?",
  "top_k": 5
}
```

**Response (200):**
```json
{
  "query": "Berapa hari hak cuti tahunan?",
  "answer": "Setiap karyawan tetap berhak atas cuti tahunan...",
  "sources": [
    {
      "title": "Kebijakan Cuti Tahunan Karyawan",
      "doc_id": "policy_cuti",
      "relevance": 0.87,
      "content": "Setiap karyawan tetap berhak atas cuti tahunan..."
    }
  ],
  "confidence": 0.87,
  "retrieval_method": "chromadb",
  "generation_method": "ollama",
  "chunks_retrieved": 4,
  "latency_ms": 1240,
  "processed_at": "2026-08-04T12:00:00"
}
```

### GET `/health`

**Response:**
```json
{
  "status": "ok",
  "version": "1.0.0",
  "chunks_indexed": 18,
  "embedder": "all-MiniLM-L6-v2",
  "llm_status": "checking..."
}
```

### POST `/ingest`

**Request:**
```json
{
  "directory": "data/documents"
}
```

**Response:**
```json
{
  "status": "ok",
  "documents_loaded": 3,
  "chunks_indexed": 18
}
```

## 3. CLI Commands

```bash
rag-cli ingest [--directory PATH] [--verbose]
rag-cli ask "pertanyaan" [--top-k K] [--verbose]
rag-cli stats
rag-cli benchmark [--file PATH]
```

## 4. Configuration Options

| Env Var | Default | Description |
|---------|---------|-------------|
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence embedding model |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `llama3.2:3b` | Ollama model name |
| `GROQ_API_KEY` | (none) | Groq API key for cloud LLM |
| `CHUNK_SIZE` | `512` | Characters per chunk |
| `CHUNK_OVERLAP` | `50` | Overlap between chunks |
| `TOP_K` | `5` | Number of chunks to retrieve |
| `SIMILARITY_THRESHOLD` | `0.3` | Minimum relevance score |
| `CHROMA_PERSIST_DIR` | `models/chroma_db` | ChromaDB storage path |
| `CHROMA_COLLECTION_NAME` | `knowledge_base` | ChromaDB collection name |
| `LOG_LEVEL` | `INFO` | Logging level |

## 5. Data Models

### Chunk
```python
@dataclass
class Chunk:
    id: str           # "policy_cuti_c0"
    doc_id: str       # "policy_cuti"
    doc_title: str    # "Kebijakan Cuti Tahunan Karyawan"
    content: str      # Chunk text content
    chunk_index: int  # 0
    total_chunks: int # 5
```

### QAOutput
```python
@dataclass
class QAOutput:
    query: str
    answer: str
    sources: list[dict]  # [{"title", "doc_id", "relevance", "content"}]
    confidence: float
    retrieval_method: str
    generation_method: str
    chunks_retrieved: int
    latency_ms: int
    processed_at: str   # ISO format
```

## 6. Dependency Versions

| Package | Version | Purpose |
|---------|---------|---------|
| `langchain` | ≥0.3.0 | RAG orchestration |
| `langchain-community` | ≥0.3.0 | LangChain integrations |
| `chromadb` | ≥0.5.0 | Vector database |
| `sentence-transformers` | ≥2.2.0 | Embeddings |
| `ollama` | ≥0.1.0 | Ollama Python client |
| `fastapi` | ≥0.109.0 | API framework |
| `uvicorn` | ≥0.27.0 | ASGI server |
| `pymupdf` | ≥1.23.0 | PDF parsing |
| `python-docx` | ≥1.0.0 | DOCX parsing |
| `typer` | ≥0.12.0 | CLI framework |
| `pytest` | ≥7.4.0 | Testing |
| `httpx` | ≥0.25.0 | HTTP client |

## 7. Test Coverage Targets

| Component | Test Cases | Target |
|-----------|------------|--------|
| `chunker.py` | 6 | 100% line coverage |
| `embedder.py` | 5 | 100% line coverage |
| `retriever.py` | 4 | 100% line coverage |
| `pipeline.py` | 6 | 100% line coverage |
| `api/main.py` | 6 | 100% endpoint coverage |
| **Total** | **27+** | **≥80% overall** |

## 8. Performance Targets

| Metric | Target | Measurement |
|--------|--------|-------------|
| Embedding latency | < 200ms/100 chunks | `benchmark.py` |
| Retrieval latency | < 100ms | ChromaDB query time |
| E2E (Ollama) | < 2s | Total `ask()` call |
| E2E (Groq) | < 3s | Total `ask()` call |
| E2E (Extractive) | < 500ms | No network required |
| Memory (idle) | < 4GB | `psutil` measurement |
| Cold start | < 5s | API server startup |
