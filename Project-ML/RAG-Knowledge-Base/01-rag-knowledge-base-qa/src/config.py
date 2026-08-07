"""
src/config.py — Konstanta, path, system prompt, dan sample dokumen.
"""
from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
MODELS_DIR = PROJECT_ROOT / "models"
CHROMA_DIR = MODELS_DIR / "chroma_db"

# Embedding model
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
EMBEDDING_DIM = 384

# Chunking
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))

# Retrieval
TOP_K = int(os.getenv("TOP_K", "5"))
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.3"))

# Ollama
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")

# Groq API
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
MAX_TOKENS = 1024
TEMPERATURE = 0.1

# ChromaDB
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "knowledge_base")

# System prompt Bahasa Indonesia
SYSTEM_PROMPT = """Kamu adalah asisten Q&A yang sangat membantu. Kamu menjawab pertanyaan berdasarkan konteks yang diberikan saja. Jika jawaban tidak ada dalam konteks, bilang dengan jujur bahwa kamu tidak tahu.

Aturan:
1. Jawablah berdasarkan konteks yang diberikan
2. Selalu sebutkan sumber (judul dokumen) dari mana jawabanmu berasal
3. Jika konteks tidak cukup, katakan "Berdasarkan konteks yang tersedia, saya tidak dapat menemukan jawaban yang pasti untuk pertanyaan ini."
4. Jawab dalam Bahasa Indonesia
5. Jika memungkinkan, kutip bagian relevan dari konteks
6. Berikan jawaban yang jelas, singkat, dan tepat
"""

# Legacy inline sample documents — superseded by data/documents/
SAMPLE_DOCUMENTS = []
