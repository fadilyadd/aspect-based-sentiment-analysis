"""Pipeline: train + predict for hate speech detection."""
from src.loader import load_data
from src.models import train as train_model, predict as predict_labels, load as load_model


def run_pipeline():
    texts, labels = load_data()
    print(f"Loaded {len(texts)} Indonesian comments (labels: {set(labels)})")
    vec, clf, acc, f1 = train_model()
    print(f"Trained LR — test accuracy: {acc:.3f}, hate-class F1: {f1:.3f}")
    samples = texts[:5]
    preds = predict_labels(vec, clf, samples)
    for p in preds:
        print(f"  [{p['label']} {p['confidence']}] {p['text_preview']}")
    return acc, f1


def predict(texts: list[str]):
    vec, clf = load_model()
    return predict_labels(vec, clf, texts)


if __name__ == "__main__":
    run_pipeline()