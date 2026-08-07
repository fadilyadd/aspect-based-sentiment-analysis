#!/usr/bin/env python3
"""
scripts/ingest_documents.py — Standalone document ingestion script.
Run: python scripts/ingest_documents.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline import KnowledgeBaseQA
from src.document_loader import DocumentLoader
from src.config import DOCUMENTS_DIR


def main():
    print("=" * 60)
    print("  Document Ingestion Script")
    print("=" * 60)

    # Load documents from disk
    loader = DocumentLoader()
    documents = list(loader.load_directory(DOCUMENTS_DIR))

    if not documents:
        print(f"\n[!] Tidak ada dokumen ditemukan di {DOCUMENTS_DIR}")
        print("    Tambahkan file .txt, .md, .pdf, atau .docx ke direktori tersebut.")
        print("    Gunakan SAMPLE_DOCUMENTS sebagai fallback.")
        from src.config import SAMPLE_DOCUMENTS
        documents = SAMPLE_DOCUMENTS
        print(f"    ✓ Loaded {len(documents)} sample documents")

    # Initialize and load
    qa = KnowledgeBaseQA()
    n_chunks = qa.load_documents(documents)

    print(f"\n✓ Berhasil indexing:")
    print(f"  • Dokumen: {len(documents)}")
    print(f"  • Chunks:  {n_chunks}")
    print(f"  • Lokasi:  {qa.vector_store.persist_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
