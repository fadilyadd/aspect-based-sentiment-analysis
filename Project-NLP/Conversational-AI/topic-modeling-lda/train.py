"""Train LDA topic model on synthetic corpus."""
from src.loader import load_data
from src.models import train, get_top_words, approximate_coherence


def main():
    texts = load_data()
    print(f"Training on {len(texts)} documents...")
    vec, lda = train(texts)
    print(f"LDA trained: {lda.n_components} topics")
    top_words = get_top_words(lda, vec)
    for topic, words in top_words.items():
        print(f"  {topic}: {', '.join(words)}")
    coh = approximate_coherence(lda, vec)
    print(f"\nCoherence: {coh}")


if __name__ == "__main__":
    main()
