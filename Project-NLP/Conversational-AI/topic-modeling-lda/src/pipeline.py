"""Pipeline: train + predict."""
from src.loader import load_data
from src.models import train, predict_topics, get_top_words, approximate_coherence, load


def run_pipeline():
    texts = load_data()
    print(f"Loaded {len(texts)} documents")
    vec, lda = train(texts)
    print(f"Trained LDA with {lda.n_components} topics")
    topics = predict_topics(vec, lda, texts[:5])
    for t in topics:
        print(f"  [{t['dominant_topic']}] {t['text_preview']}")
    top_words = get_top_words(lda, vec)
    print("\nTop words per topic:")
    for topic, words in top_words.items():
        print(f"  {topic}: {', '.join(words)}")
    coh = approximate_coherence(lda, vec)
    print(f"\nApproximate coherence: {coh}")


def predict(texts: list[str]):
    vec, lda = load()
    return predict_topics(vec, lda, texts)


if __name__ == "__main__":
    run_pipeline()
