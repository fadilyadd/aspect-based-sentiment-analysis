"""Extractive QA: keyword-overlap scoring + top-match span selection."""
from pathlib import Path
import numpy as np
import joblib

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

STOP = {"the", "a", "an", "is", "are", "was", "were", "of", "in", "on", "at", "to", "for", "and", "or", "but", "what", "who", "where", "when", "how", "why", "?"}


def _keywords(text: str) -> set[str]:
    return {w.lower().strip(".,;:") for w in text.split() if w.lower() not in STOP and len(w) > 2}


def _spans(context: str, k: int = 4) -> list[str]:
    words = context.split()
    return [" ".join(words[i:i + k]) for i in range(len(words) - k + 1)]


def answer(context: str, question: str) -> str:
    qkeys = _keywords(question)
    if not qkeys:
        return context.split(".")[0]
    best_span, best_score = "", -1
    for span in _spans(context, k=4):
        skeys = _keywords(span)
        if not skeys:
            continue
        overlap = len(qkeys & skeys) / len(qkeys | skeys)
        # bias toward shorter spans (more likely to be a focused answer)
        score = overlap - 0.01 * len(span)
        if score > best_score:
            best_score = score
            best_span = span
    return best_span.strip(".,;:") if best_span else context.split(".")[0]


def train(contexts, questions, answers, seed: int = 42):
    # No real training; this is rule-based. Cache args for completeness.
    joblib.dump({"contexts": contexts[:5], "questions": questions[:5]},
                MODELS_DIR / "qa_meta.pkl")


def load():
    return None


def predict(contexts: list[str], questions: list[str]) -> list[dict]:
    return [{"context": c[:80] + "...", "question": q, "answer": answer(c, q)}
            for c, q in zip(contexts, questions)]


def accuracy(contexts, questions, answers) -> float:
    preds = [answer(c, q) for c, q in zip(contexts, questions)]
    gold = [a.lower() for a in answers]
    p = [a.lower() for a in preds]
    correct = sum(1 for x, y in zip(p, gold) if y in x or x in y)
    return round(correct / max(1, len(gold)), 3)
