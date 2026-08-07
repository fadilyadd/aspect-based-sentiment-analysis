"""Synthetic data loader for sentence similarity."""
import numpy as np

SEED = 42

TOPICS = {
    "weather": ["The sky is cloudy today", "It might rain later", "The sun is shining bright", "Weather forecast says snow", "A warm breeze blows outside"],
    "food": ["I love eating fresh fruits", "The restaurant serves pasta", "Chocolate cake is delicious", "Healthy vegetables are important", "Spicy food tastes amazing"],
    "travel": ["We visited Paris last summer", "The flight was delayed", "A new hotel opened downtown", "Traveling by train is scenic", "The beach has golden sand"],
    "technology": ["The computer runs very fast", "Smartphones have many apps", "The internet connection dropped", "Software updates are available", "Artificial intelligence grows fast"],
    "music": ["The band played all night", "Classical music soothes the soul", "Jazz improvisation is creative", "Pop songs are catchy", "The concert was sold out"],
    "sports": ["The team won the championship", "Running improves health", "Basketball players are tall", "Swimming is great exercise", "Football match ended in a draw"],
}


def generate_pairs(n=300):
    rng = np.random.RandomState(SEED)
    s1_list, s2_list, scores = [], [], []

    topics = list(TOPICS.keys())
    for i in range(n):
        topic = rng.choice(topics)
        sentences = TOPICS[topic]
        s1 = rng.choice(sentences)
        s2 = rng.choice(sentences)

        # Similarity based on topic match + word overlap
        w1 = set(s1.lower().split())
        w2 = set(s2.lower().split())
        overlap = len(w1 & w2)
        base_sim = 0.5 if s1 == s2 else 0.3
        noise = rng.normal(0, 0.12)
        sim = max(0.0, min(1.0, base_sim + overlap * 0.05 + noise))

        s1_list.append(s1)
        s2_list.append(s2)
        scores.append(round(sim, 3))

    return s1_list, s2_list, scores
