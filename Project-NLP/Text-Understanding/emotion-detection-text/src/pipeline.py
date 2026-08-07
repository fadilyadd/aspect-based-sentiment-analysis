"""Pipeline: train + predict for emotion detection."""
from src.loader import EMOTIONS, generate_texts
from src.models import train as train_model, predict as predict_emotions, load as load_model


def run_pipeline():
    texts, labels = generate_texts(n=400)
    print(f"Loaded {len(texts)} texts across {len(set(labels))} emotions")
    vec, clf, acc = train_model()
    print(f"Trained classifier, test accuracy: {acc:.3f}")
    sample_preds = predict_emotions(vec, clf, texts[:5])
    for p in sample_preds:
        print(f"  [{p['emotion']} {p['confidence']}] {p['text_preview']}")
    return acc


def predict(texts: list[str]):
    vec, clf = load_model()
    return predict_emotions(vec, clf, texts)


if __name__ == "__main__":
    run_pipeline()