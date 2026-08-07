"""
src/document_loader.py — Load documents from various formats (txt, md, pdf, docx).
"""
from pathlib import Path
from typing import Iterator

from .types import Chunk


class DocumentLoader:
    """
    Load documents from various formats and convert them to a standard dict format.

    Supported formats: .txt, .md, .pdf, .docx

    Usage:
        loader = DocumentLoader()
        for doc in loader.load_directory("data/documents/"):
            print(doc["title"], doc["content"][:100])
    """

    def load(self, file_path: str | Path) -> dict | None:
        """Load a single document file."""
        path = Path(file_path)
        if not path.exists():
            return None

        suffix = path.suffix.lower()

        if suffix in (".txt", ".md"):
            return self._load_text(path)
        elif suffix == ".pdf":
            return self._load_pdf(path)
        elif suffix == ".docx":
            return self._load_docx(path)
        else:
            return None

    def load_directory(self, dir_path: str | Path) -> Iterator[dict]:
        """Load all supported documents from a directory."""
        dir_path = Path(dir_path)
        if not dir_path.exists():
            return

        for path in dir_path.iterdir():
            if path.is_file() and path.suffix.lower() in (".txt", ".md", ".pdf", ".docx"):
                doc = self.load(path)
                if doc:
                    yield doc

    def _load_text(self, path: Path) -> dict:
        """Load a .txt or .md file."""
        content = path.read_text(encoding="utf-8")
        return {
            "id": path.stem,
            "title": path.stem.replace("_", " ").replace("-", " ").title(),
            "category": "Document",
            "content": content.strip(),
        }

    def _load_pdf(self, path: Path) -> dict:
        """Load a PDF file using PyMuPDF."""
        try:
            import fitz  # PyMuPDF
        except ImportError:
            raise ImportError("PyMuPDF not installed: pip install pymupdf")

        text_parts = []
        with fitz.open(path) as doc:
            for page in doc:
                page_text = page.get_text()
                if page_text.strip():
                    text_parts.append(page_text.strip())

        return {
            "id": path.stem,
            "title": path.stem.replace("_", " ").replace("-", " ").title(),
            "category": "PDF Document",
            "content": "\n\n".join(text_parts),
        }

    def _load_docx(self, path: Path) -> dict:
        """Load a .docx file using python-docx."""
        try:
            import docx
        except ImportError:
            raise ImportError("python-docx not installed: pip install python-docx")

        doc = docx.Document(path)
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        return {
            "id": path.stem,
            "title": path.stem.replace("_", " ").replace("-", " ").title(),
            "category": "Word Document",
            "content": "\n".join(paragraphs),
        }
