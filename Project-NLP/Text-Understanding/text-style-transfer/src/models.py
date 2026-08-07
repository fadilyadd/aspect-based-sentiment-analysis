"""Style transfer: rule-based word substitution (formal ↔ informal)."""
from pathlib import Path
import numpy as np
import joblib

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Informal -> Formal
INF_TO_FRM = {
    "yo": "Hello", "hey": "Greetings", "u": "you", "ur": "your",
    "pls": "please", "plz": "please", "thx": "thank you", "thanks": "thank you",
    "btw": "by the way", "lol": "", "lmao": "", "idk": "I do not know",
    "gonna": "going to", "wanna": "would like to", "gotta": "must",
    "check out": "please review", "meetup": "meeting", "doc": "document",
    "thing": "product", "stuff": "materials", "asap": "at your earliest convenience",
}
# Formal -> Informal
FRM_TO_INF = {
    "Hello": "hey", "Greetings": "yo", "please": "pls", "thank you": "thx",
    "I would like to": "i wanna", "I am writing to": "just letting u know",
    "We appreciate": "thanks", "It is my pleasure to": "happy to",
    "regarding": "about", "inform you": "let u know", "upcoming": "soon",
    "attached document": "doc i sent", "prompt response": "quick reply",
    "assistance": "help", "matter": "thing", "product": "thing",
}


def transfer(text: str, target: str) -> str:
    out = text
    table = INF_TO_FRM if target == "formal" else FRM_TO_INF
    # sort by length desc so longer phrases match first
    for k in sorted(table.keys(), key=len, reverse=True):
        if k in out:
            out = out.replace(k, table[k])
    return out


def train(texts, src_styles, tgt_styles, seed: int = 42):
    joblib.dump({"size": len(texts)}, MODELS_DIR / "style_meta.pkl")


def load():
    return None


def predict(texts: list[str], target_styles: list[str]) -> list[dict]:
    return [{"original": t, "target_style": ts, "transformed": transfer(t, ts)}
            for t, ts in zip(texts, target_styles)]


def bleu_like(preds: list[str], refs: list[str]) -> float:
    """BLEU-1 precision: fraction of pred unigrams in reference."""
    scores = []
    for p, r in zip(preds, refs):
        pw = p.lower().split(); rw = r.lower().split()
        if not pw:
            scores.append(0.0); continue
        # token overlap
        from collections import Counter
        c_p, c_r = Counter(pw), Counter(rw)
        overlap = sum((c_p & c_r).values())
        scores.append(overlap / len(pw))
    return round(float(np.mean(scores)), 3)
