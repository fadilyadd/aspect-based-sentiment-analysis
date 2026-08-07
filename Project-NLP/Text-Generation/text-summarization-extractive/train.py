#!/usr/bin/env python3
"""train.py — Extractive Text Summarization"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from src.models import SummarizerModel

SAMPLE_TEXTS = [
    "The Internet has revolutionized modern communication. Email allows instant messages across the world. Social media platforms connect billions of people daily. Online video calls have replaced many in-person meetings. Mobile devices enable constant connectivity. The digital age has transformed how we work and live.",
    "Exercise provides numerous health benefits for both body and mind. Regular physical activity strengthens muscles and bones. It improves cardiovascular health and boosts immune function. Exercise also reduces stress and anxiety levels. Doctors recommend at least 30 minutes of activity daily.",
    "Artificial intelligence is changing industries across the globe. Machine learning algorithms power recommendation systems. Computer vision enables facial recognition technology. Natural language processing drives virtual assistants. AI automation is reshaping the future of work.",
]


def main():
    print("Training extractive summarization model...")
    model = SummarizerModel(top_k=3)
    # TF-IDF vectorizer is unsupervised — train by fitting on corpus
    model.train(SAMPLE_TEXTS, SAMPLE_TEXTS)
    os.makedirs("models", exist_ok=True)
    model.save("models/summarizer.pkl")
    print("Model saved to models/summarizer.pkl")

    # Quick verify
    test = "First sentence here. Second sentence talks about data. Third mentions learning. Fourth covers AI. Fifth concludes with future."
    summary = model.summarize(test)
    print(f"Test: {len(summary)} sentences extracted from {len(model._tokenize(test))} input sentences")


if __name__ == "__main__":
    main()
