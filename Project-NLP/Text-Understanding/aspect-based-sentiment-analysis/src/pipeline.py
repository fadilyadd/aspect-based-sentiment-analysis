"""Pipeline: train + predict."""
from src.loader import load_data
from src.models import train, predict, load


def run_pipeline():
    df = load_data()
    print(f"Loaded {len(df)} reviews")
    vec, clfs, accs = train(df)
    print("Per-aspect accuracy:")
    for a, acc in accs.items():
        print(f"  {a}: {acc:.3f}")
    sample = df["review_text"].head(5).tolist()
    results = predict(vec, clfs, sample)
    for r in results:
        summary = {a: r["aspects"][a]["sentiment"] for a in r["aspects"]}
        print(f"  {r['text_preview'][:50]}... -> {summary}")


def predict_texts(texts):
    vec, clfs = load()
    return predict(vec, clfs, texts)


if __name__ == "__main__":
    run_pipeline()