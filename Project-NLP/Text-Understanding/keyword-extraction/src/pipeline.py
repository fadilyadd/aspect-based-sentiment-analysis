"""Pipeline: train + keyword extraction."""
from src.loader import load_data
from src.models import train as train_model, extract_keywords, load as load_model


def run_pipeline():
    docs, truths = load_data()
    print(f"Loaded {len(docs)} documents across {len(truths)} topics")
    vec = train_model()
    print(f"Trained TF-IDF vocabulary: {len(vec.get_feature_names_out())} terms")
    sample_kw = extract_keywords(vec, docs[:5], top_k=5)
    for i, kws in enumerate(sample_kw):
        print(f"  doc{i}: {kws} | truth: {sorted(truths[i])}")
    prec = sum(
        1 for i in range(len(docs))
        if truths[i] and len(set(extract_keywords(vec, [docs[i]], top_k=5)[0]) & truths[i]) > 0
    ) / len(docs)
    print(f"\nApprox precision@5: {prec:.3f}")
    return prec


def predict(texts: list[str], top_k: int = 5):
    vec = load_model()
    return extract_keywords(vec, texts, top_k=top_k)


if __name__ == "__main__":
    run_pipeline()