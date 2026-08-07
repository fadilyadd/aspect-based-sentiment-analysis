"""Synthetic data loader for language model fine-tuning."""
import numpy as np

SEED = 42

PROMPTS = [
    "The weather today is",
    "I want to learn how to",
    "Please help me find the",
    "What is the best way to",
    "Can you explain why the",
    "The most important thing is",
    "I think we should try to",
    "How do I make sure that",
    "When the sun sets in the",
    "If you look at the data,",
    "The project needs more",
    "We should improve the",
    "According to the report,",
    "The system processes the",
    "I believe the solution is",
]

COMPLETION_TEMPLATES = [
    "it will be a great day.",
    "complete this task easily.",
    "best available option now.",
    "achieve our goals quickly.",
    "sky turns dark tonight.",
    "quality matters most here.",
    "approach works better now.",
    "results are coming soon.",
    "model works very well.",
    "design meets all needs.",
    "analysis shows clear trends.",
    "function handles all cases.",
    "strategy covers all angles.",
    "framework supports all features.",
    "method improves accuracy.",
]


def generate_pairs(n=200):
    rng = np.random.RandomState(SEED)
    prompts, completions, scores = [], [], []

    for i in range(n):
        prompt = rng.choice(PROMPTS)
        completion = rng.choice(COMPLETION_TEMPLATES)
        # Synthetic perplexity: 15-45, driven by shared word overlap
        shared = sum(1 for w in prompt.lower().split() if w in completion.lower().split())
        base_score = 30.0
        overlap_bonus = shared * 3.0
        noise = rng.normal(0, 5)
        score = max(15.0, min(45.0, base_score - overlap_bonus + noise))
        prompts.append(prompt)
        completions.append(completion)
        scores.append(round(score, 2))

    return prompts, completions, scores
