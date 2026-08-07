"""Synthetic documents loader for keyword extraction."""
import numpy as np

SEED = 42

TOPICS = {
    "tech": ["software", "computer", "algorithm", "data", "cloud", "developer", "code", "system", "machine", "learning"],
    "health": ["doctor", "patient", "medicine", "hospital", "treatment", "disease", "health", "clinic", "surgery", "vaccine"],
    "business": ["market", "company", "stock", "revenue", "profit", "investor", "trade", "growth", "capital", "merger"],
    "sports": ["team", "game", "score", "player", "match", "tournament", "coach", "win", "league", "championship"],
    "entertainment": ["movie", "music", "actor", "film", "concert", "show", "celebrity", "song", "album", "performance"],
    "science": ["research", "experiment", "hypothesis", "theory", "study", "discovery", "physics", "biology", "chemistry", "lab"],
    "politics": ["government", "election", "policy", "president", "law", "congress", "vote", "campaign", "party", "democracy"],
}


def generate(n: int = 200, seed: int = SEED):
    rng = np.random.RandomState(seed)
    topic_names = list(TOPICS.keys())
    pool = topic_names * (n // len(topic_names) + 1)
    rng.shuffle(pool)
    docs, truths = [], []
    for i in range(n):
        topic = pool[i]
        words = TOPICS[topic]
        n_main = rng.randint(8, 15)
        main_words = rng.choice(words, size=n_main, replace=True)
        n_noise = rng.randint(3, 8)
        all_noise = [w for t, ws in TOPICS.items() if t != topic for w in ws]
        noise_words = rng.choice(all_noise, size=min(n_noise, len(all_noise)), replace=True)
        tokens = list(main_words) + list(noise_words)
        rng.shuffle(tokens)
        docs.append(" ".join(tokens))
        truths.append(set(words[:5]))
    return docs, truths


def load_data():
    return generate(n=200, seed=SEED)
