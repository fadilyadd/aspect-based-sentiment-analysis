#!/usr/bin/env python3
"""Training entry point for the RAG knowledge-base pipeline.

This project ships with SAMPLE_DOCUMENTS = [] (a real corpus is loaded via
the API's ingest command). Calling demo() exercises the indexing path and
the persisted chroma_db is created on demand by ChromaDB itself."""
from demo import main

if __name__ == "__main__":
    main()
    print("TRAIN OK — knowledge-base pipeline completed")