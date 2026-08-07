"""
tests/test_embedder.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from src.embedder import Embedder


def test_embedder_loads():
    e = Embedder()
    e.load()
    assert e.model is not None or e._use_fallback is True


def test_embedder_output_shape(embedder):
    texts = ["Halo dunia", "Apa kabar?"]
    vectors = embedder.embed(texts)
    assert vectors.shape[0] == 2
    assert vectors.shape[1] > 0


def test_embedder_consistency(embedder):
    text = "Ini adalah teks uji coba"
    v1 = embedder.embed([text])[0]
    v2 = embedder.embed([text])[0]
    diff = np.abs(v1 - v2).max()
    assert diff < 1e-5, "Same text should produce same embedding"


def test_embedder_normalized(embedder):
    texts = ["Teks pertama", "Teks kedua"]
    vectors = embedder.embed(texts)
    norms = np.linalg.norm(vectors, axis=1)
    assert np.allclose(norms, 1.0), "Embeddings should be L2-normalized"


def test_embedder_empty_input(embedder):
    vectors = embedder.embed([])
    assert vectors.shape == (0,)


def test_embedder_single(embedder):
    text = "Teks tunggal"
    vec = embedder.embed_single(text)
    assert vec.shape[0] > 0
