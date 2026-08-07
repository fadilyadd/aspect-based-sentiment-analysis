"""Pipeline: train + score + predict."""
from src.loader import generate_texts
from src.models import train, predict, precision_recall


def run_pipeline():
    texts, labels, _ = generate_texts()
    print(f"Loaded {len(texts)} texts")
    train(texts, labels)
    print("Trained profanity classifier")
    prec, rec = precision_recall(texts, labels)
    print(f"Precision: {prec}  Recall: {rec}")
    samples = texts[:5]
    results = predict(samples)
    for r in results:
        print(f"  clean={r['is_clean']} {r['text'][:60]}...")


def predict_texts(texts: list[str]):
    return predict(texts)


if __name__ == "__main__":
    run_pipeline()
