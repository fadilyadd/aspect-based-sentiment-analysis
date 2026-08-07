"""
api/main.py — FastAPI application for Knowledge Base Q&A.
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.pipeline import KnowledgeBaseQA
from src.config import SAMPLE_DOCUMENTS
from src.document_loader import DocumentLoader

app = FastAPI(
    title="Knowledge Base Q&A API",
    description="RAG-powered Q&A over your documents — ask questions in natural language (Bahasa Indonesia).",
    version="1.0.0",
)

# CORS middleware for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy init pipeline
_pipeline: Optional[KnowledgeBaseQA] = None


def get_pipeline() -> KnowledgeBaseQA:
    global _pipeline
    if _pipeline is None:
        groq_key = os.environ.get("GROQ_API_KEY")
        _pipeline = KnowledgeBaseQA(groq_api_key=groq_key)
        _pipeline.load_documents(SAMPLE_DOCUMENTS)
    return _pipeline


class AskRequest(BaseModel):
    query: str = Field(..., min_length=3, description="Pertanyaan dalam bahasa natural")
    top_k: Optional[int] = Field(None, ge=1, le=20, description="Jumlah chunk yang di-retrieve")


class IngestRequest(BaseModel):
    directory: str = Field(
        default="data/documents",
        description="Path ke direktori dokumen",
    )


@app.get("/health")
async def health():
    """Health check endpoint."""
    p = get_pipeline()
    return {
        "status": "ok",
        "version": "1.0.0",
        "chunks_indexed": len(p),
        "embedder": "all-MiniLM-L6-v2",
        "llm_status": "checking...",
    }


@app.get("/")
async def root():
    """Root endpoint with API metadata."""
    return {
        "message": "Knowledge Base Q&A API",
        "version": "1.0.0",
        "docs": "/docs",
        "sample_questions": [
            "Berapa hari hak cuti tahunan karyawan?",
            "Bagaimana proses pengajuan cuti?",
            "Apa saja kriteria merge Pull Request?",
            "Berapa stipend internet untuk karyawan remote?",
            "Jam berapa daily standup dilakukan?",
        ],
    }


@app.post("/ask")
async def ask(request: AskRequest):
    """
    Ajukan pertanyaan ke knowledge base.

    Returns jawaban beserta sumber dan metadata.
    """
    try:
        pipeline = get_pipeline()
        result = pipeline.ask(request.query, top_k=request.top_k)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest")
async def ingest(request: IngestRequest):
    """
    Re-ingest dokumen dari direktori tertentu ke ChromaDB.
    """
    try:
        loader = DocumentLoader()
        documents = list(loader.load_directory(request.directory))
        if not documents:
            return {
                "status": "no_documents",
                "message": f"Tidak ada dokumen ditemukan di {request.directory}",
                "chunks_indexed": 0,
            }

        pipeline = get_pipeline()
        pipeline.vector_store.clear()
        n_chunks = pipeline.load_documents(documents)

        return {
            "status": "ok",
            "documents_loaded": len(documents),
            "chunks_indexed": n_chunks,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
