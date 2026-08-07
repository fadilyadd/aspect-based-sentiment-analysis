"""Pipeline: train + predict + score."""
from src.loader import load_pairs
from src.models import train, predict, accuracy


def run_pipeline():
    s1, s2, y = load_pairs()
    print(f"Loaded {len(s1)} sentence pairs")
    train(s1, s2, y)
    print("Trained paraphrase classifier")
    acc = accuracy(s1, s2, y)
    print(f"Accuracy: {acc}")
    samples = list(zip(s1[:5], s2[:5]))
    for a, b in samples:
        r = predict([a], [b])[0]
        print(f"  [{r['label']}] {a} <-> {b}")


def predict_pairs(pairs: list[tuple[str, str]]):
    s1 = [p[0] for p in pairs]; s2 = [p[1] for p in pairs]
    return predict(s1, s2)


if __name__ == "__main__":
    run_pipeline()
