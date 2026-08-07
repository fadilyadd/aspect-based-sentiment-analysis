#!/usr/bin/env python3
"""Train the fake news detector model."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from src.pipeline import FakeNewsPipeline

if __name__ == '__main__':
    print("=" * 60)
    print("  Fake News Detector — Model Training")
    print("=" * 60)
    retrain = '--retrain' in sys.argv or '-r' in sys.argv
    if retrain:
        print("[train] Retrain flag detected — will retrain even if model exists.")

    pipeline = FakeNewsPipeline()
    metrics = pipeline.run(retrain=retrain)

    print("\n[train] Training complete!")
    print(f"[train] Model saved at: models/fake_news_model.pkl")
    print(f"[train] Final metrics: {metrics}")
