"""Pipeline: train, score, predict."""
from src.loader import load_sentences
from src.models import train, predict, entity_f1


def run_pipeline():
    texts = load_sentences()
    print(f"Loaded {len(texts)} sentences")
    train(texts)
    print("Trained NER confidence scorer")
    f1 = entity_f1(texts)
    print(f"Entity-level F1: {f1}")
    sample = texts[:5]
    results = predict(sample)
    for r in results:
        print(f"  {r['text'][:60]}...")
        for e in r["entities"]:
            print(f"    {e['label']}: {e['text']} ({e['confidence']})")


def predict_texts(texts):
    return predict(texts)


if __name__ == "__main__":
    run_pipeline()
