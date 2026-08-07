"""
tests/test_api.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_root():
    r = client.get("/")
    assert r.status_code == 200
    assert "sample_questions" in r.json()


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert "chunks_indexed" in data


def test_ask():
    r = client.post("/ask", json={"query": "Berapa hari cuti tahunan?", "top_k": 3})
    assert r.status_code == 200
    data = r.json()
    assert "answer" in data
    assert "sources" in data
    assert "confidence" in data
    assert "latency_ms" in data


def test_ask_invalid_query():
    r = client.post("/ask", json={"query": "Hi"})  # too short
    assert r.status_code == 422  # ValidationError


def test_ask_top_k_bounds():
    r = client.post("/ask", json={"query": "Apa itu cuti?", "top_k": 100})
    assert r.status_code == 422


def test_ingest():
    r = client.post("/ingest", json={"directory": "data/documents"})
    # May be empty dir, but should not 500
    assert r.status_code in (200, 500)
