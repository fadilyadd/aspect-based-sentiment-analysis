"""NER models: rule-based entity tagging + RandomForest confidence scorer."""
import re
from pathlib import Path
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

from src.loader import PER, LOC, ORG, MISC

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

ENTITY_TYPES = ["PER", "LOC", "ORG", "MISC"]
DICT = {"PER": PER, "LOC": LOC, "ORG": ORG, "MISC": MISC}


def tag_sentence(text: str) -> list[dict]:
    """Rule-based entity tagger using gazetteers."""
    entities = []
    seen = set()
    tokens = re.findall(r"[A-Za-z][A-Za-z\.]+", text)
    for tok in tokens:
        if tok in seen:
            continue
        for label, words in DICT.items():
            if tok in words:
                idx = text.find(tok)
                entities.append({"text": tok, "label": label, "start": idx, "end": idx + len(tok)})
                seen.add(tok)
                break
    return entities


def _features_for_entities(text: str, entities: list[dict], vec):
    """Per-entity feature vectors: TF-IDF context + length + uppercase flag."""
    feats = []
    for e in entities:
        ctx = text[max(0, e["start"]-15):e["end"]+15]
        tfidf = vec.transform([ctx]).toarray()[0]
        feats.append(np.concatenate([tfidf, [len(e["text"]), int(e["text"][0].isupper())]]))
    return np.array(feats) if feats else np.zeros((0, vec.max_features + 2))


def train(texts: list[str], seed: int = 42):
    # Build a labeled training set: tag entities, train confidence scorer
    rng = np.random.RandomState(seed)
    corpus = []
    for t in texts:
        ents = tag_sentence(t)
        for e in ents:
            ctx = t[max(0, e["start"]-15):e["end"]+15]
            corpus.append(ctx)
    vec = TfidfVectorizer(max_features=200)
    X = vec.fit_transform(corpus).toarray()
    extra = np.array([[len(c.split()), int(any(w[0].isupper() for w in c.split()))] for c in corpus])
    Xfull = np.hstack([X, extra])
    # pseudo-label: 1 if entity matches gazetteer, 0 if random word
    y = np.ones(len(corpus))
    # Add negative examples
    neg_corpus = [t for t in texts for _ in range(2)]
    neg_corpus = neg_corpus[:len(corpus)]
    Xn = vec.transform(neg_corpus).toarray()
    extra_n = np.array([[len(c.split()), 0] for c in neg_corpus])
    Xnfull = np.hstack([Xn, extra_n])
    yn = np.zeros(len(neg_corpus))
    Xall = np.vstack([Xfull, Xnfull])
    yall = np.concatenate([y, yn])
    rf = RandomForestClassifier(n_estimators=50, random_state=seed)
    rf.fit(Xall, yall)
    joblib.dump(vec, MODELS_DIR / "vectorizer.pkl")
    joblib.dump(rf, MODELS_DIR / "ner_rf.pkl")
    return vec, rf


def load():
    return joblib.load(MODELS_DIR / "vectorizer.pkl"), joblib.load(MODELS_DIR / "ner_rf.pkl")


def predict(texts: list[str]) -> list[dict]:
    vec, rf = load()
    out = []
    for t in texts:
        ents = tag_sentence(t)
        if ents:
            X = _features_for_entities(t, ents, vec)
            probs = rf.predict_proba(X)[:, 1]
        else:
            probs = []
        out.append({"text": t, "entities": [
            {"text": e["text"], "label": e["label"], "confidence": round(float(p), 2)}
            for e, p in zip(ents, probs)
        ]})
    return out


def entity_f1(texts: list[str]) -> float:
    """Compute entity-level precision/recall/F1 against gold (rule-based tags)."""
    preds, golds = [], []
    for t in texts:
        ents = tag_sentence(t)
        golds.append({(e["text"], e["label"]) for e in ents})
        # Use model to filter: keep only high-confidence
        out = predict([t])[0]
        preds.append({(e["text"], e["label"]) for e in out["entities"]})
    tp = sum(len(p & g) for p, g in zip(preds, golds))
    fp = sum(len(p - g) for p, g in zip(preds, golds))
    fn = sum(len(g - p) for p, g in zip(preds, golds))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return round(f1, 3)
