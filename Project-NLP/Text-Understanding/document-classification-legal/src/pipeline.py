"""Pipeline: train + predict."""
from src.loader import load_data
from src.models import train, predict, load


def run_pipeline():
    df = load_data()
    print(f"Loaded {len(df)} documents ({df['category'].nunique()} categories)")
    vec, clf, acc, report = train(df)
    print(f"Accuracy: {acc:.3f}")
    print("Per-class precision/recall/F1:")
    for cat, m in report.items():
        if cat in ("accuracy", "macro avg", "weighted avg"):
            continue
        print(f"  {cat}: P={m['precision']:.2f} R={m['recall']:.2f} F1={m['f1-score']:.2f}")
    sample = df["doc_text"].head(5).tolist()
    results = predict(vec, clf, sample)
    for r in results:
        print(f"  [{r['category']}] {r['text_preview']}")


def predict_docs(texts):
    vec, clf = load()
    return predict(vec, clf, texts)


if __name__ == "__main__":
    run_pipeline()