"""Pipeline: train + score + predict."""
import numpy as np
from src.loader import load_styles
from src.models import train, predict, bleu_like, transfer


INFORMAL_REFS = [
    "yo can you help me with this?",
    "please review the attached document.",
    "letting you know about the upcoming meeting.",
    "thank you for the quick response!",
    "happy to share our new product with you.",
]
FORMAL_REFS = [
    "Hello, I would like your assistance with this matter.",
    "Please find the attached document for your review.",
    "I am writing to inform you of the upcoming meeting.",
    "We appreciate your prompt response.",
    "It is my pleasure to share our product.",
]


def run_pipeline():
    texts, src, tgt = load_styles()
    print(f"Loaded {len(texts)} sentences")
    train(texts, src, tgt)
    print("Initialized style-transfer rules")
    preds = [transfer(t, ts) for t, ts in zip(texts, tgt)]
    rng = np.random.RandomState(42)
    real_refs = [rng.choice(INFORMAL_REFS if ts == "informal" else FORMAL_REFS) for ts in tgt]
    score = bleu_like(preds, real_refs)
    print(f"BLEU-1 (style consistency): {score}")
    for i in range(3):
        r = predict([texts[i]], [tgt[i]])[0]
        print(f"  [{src[i]}->{r['target_style']}] {r['original'][:50]}")
        print(f"     => {r['transformed']}")


def predict_texts(items):
    return predict([i["text"] for i in items], [i["target_style"] for i in items])


if __name__ == "__main__":
    run_pipeline()