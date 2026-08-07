"""Pipeline: train vocab + evaluate correction accuracy."""
from src.loader import load_data
from src.models import train, correct_sentence, load


def run_pipeline():
    miss, corr = load_data()
    print(f"Loaded {len(miss)} sentence pairs")
    vocab = train()
    print(f"Vocab size: {len(vocab)}")
    correct_count = 0
    for m, c in zip(miss, corr):
        out = correct_sentence(m, vocab)
        if out.lower() == c.lower():
            correct_count += 1
        else:
            print(f"  WRONG: '{m}' -> '{out}' (expected '{c}')")
    acc = correct_count / len(miss)
    print(f"Accuracy: {acc:.3f} ({correct_count}/{len(miss)})")


def correct(text: str):
    vocab = load()
    return correct_sentence(text, vocab)


if __name__ == "__main__":
    run_pipeline()
