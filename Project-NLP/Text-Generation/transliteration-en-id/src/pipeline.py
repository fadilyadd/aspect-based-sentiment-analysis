"""Pipeline: train + score + predict."""
from src.loader import generate_pairs
from src.models import train, predict, accuracy


def run_pipeline():
    en, idn = generate_pairs()
    print(f"Loaded {len(en)} word pairs")
    train(en, idn)
    print("Initialized transliteration rules")
    acc = accuracy(en, idn)
    print(f"Char-level accuracy: {acc}")
    for w in en[:5]:
        r = predict([w])[0]
        print(f"  {r['english']} -> {r['indonesian']}")


def predict_words(words: list[str]):
    return predict(words)


if __name__ == "__main__":
    run_pipeline()
