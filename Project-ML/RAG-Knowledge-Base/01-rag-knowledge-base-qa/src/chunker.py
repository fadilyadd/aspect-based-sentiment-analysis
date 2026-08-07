"""
src/chunker.py — Split documents into overlapping chunks for embedding.
"""
import re
from dataclasses import dataclass

from .types import Chunk


class DocumentChunker:
    """
    Split documents into overlapping chunks suitable for embedding.

    Usage:
        chunker = DocumentChunker(chunk_size=512, overlap=50)
        chunks = chunker.chunk(doc)
        all_chunks = chunker.chunk_all(documents)
    """

    def __init__(self, chunk_size: int = 512, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, doc: dict) -> list[Chunk]:
        """Chunk a single document."""
        content = re.sub(r"\s+", " ", doc.get("content", "")).strip()
        doc_id = doc.get("id", "unknown")
        title = doc.get("title", "Untitled")

        paragraphs = [p.strip() for p in content.split("\n") if p.strip()]
        chunks: list[Chunk] = []
        current = ""
        idx = 0

        for para in paragraphs:
            if len(current) + len(para) + 1 <= self.chunk_size:
                current += " " + para
            else:
                if current.strip():
                    chunks.append(Chunk(
                        id=f"{doc_id}_c{idx}",
                        doc_id=doc_id,
                        doc_title=title,
                        content=current.strip(),
                        chunk_index=idx,
                        total_chunks=0,
                    ))
                    idx += 1
                words = current.split()
                if len(words) > 8:
                    current = " ".join(words[-8:]) + " " + para
                else:
                    current = para

        if current.strip():
            chunks.append(Chunk(
                id=f"{doc_id}_c{idx}",
                doc_id=doc_id,
                doc_title=title,
                content=current.strip(),
                chunk_index=idx,
                total_chunks=0,
            ))

        n = len(chunks)
        for c in chunks:
            c.total_chunks = n
        return chunks

    def chunk_all(self, docs: list[dict]) -> list[Chunk]:
        """Chunk all documents."""
        out = []
        for doc in docs:
            out.extend(self.chunk(doc))
        return out
