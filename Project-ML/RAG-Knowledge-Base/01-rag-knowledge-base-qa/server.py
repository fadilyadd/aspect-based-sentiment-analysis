"""
server.py — Flask API for 01-rag Knowledge Base Q&A
Run: python server.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from flask import Flask, request, jsonify
from src.pipeline import KnowledgeBaseQA
from src.document_loader import DocumentLoader

app = Flask(__name__)
qa = KnowledgeBaseQA()
loader = DocumentLoader()
documents = list(loader.load_directory("data/documents/"))
if documents:
    qa.load_documents(documents)
    print(f"[Server] Indexed {len(documents)} documents → {len(qa)} chunks")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": "01-rag", "version": "1.0.0", "chunks": len(qa)})


@app.route("/ask", methods=["POST"])
def ask():
    body = request.get_json()
    query = body.get("query", "")
    top_k = body.get("top_k")
    result = qa.ask(query, top_k=top_k)
    return jsonify({
        "query": result.query,
        "answer": result.answer,
        "sources": result.sources,
        "confidence": result.confidence,
        "chunks_retrieved": result.chunks_retrieved,
        "latency_ms": result.latency_ms,
        "processed_at": result.processed_at,
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5009, debug=True)
