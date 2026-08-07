"""Pipeline: train + score + predict."""
from src.loader import load_qa
from src.models import train, predict, accuracy


def run_pipeline():
    ctx, q, a = load_qa()
    print(f"Loaded {len(ctx)} QA pairs")
    train(ctx, q, a)
    print("Initialized QA scorer (rule-based)")
    acc = accuracy(ctx, q, a)
    print(f"Match accuracy: {acc}")
    for i in range(3):
        r = predict([ctx[i]], [q[i]])[0]
        print(f"  Q: {r['question']}")
        print(f"  A: {r['answer']}  (gold: {a[i]})")


def predict_qa(pairs):
    return predict([p["context"] for p in pairs], [p["question"] for p in pairs])


if __name__ == "__main__":
    run_pipeline()
