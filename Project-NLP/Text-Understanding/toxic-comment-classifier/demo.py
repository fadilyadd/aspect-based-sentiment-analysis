#!/usr/bin/env python3
"""Demo script for the toxic comment classifier API."""
import os
import sys
import requests

sys.path.insert(0, os.path.dirname(__file__))
from src.pipeline import ToxicCommentPipeline

API_BASE = "http://localhost:6006"

SAMPLE_COMMENTS = [
    "Great article! I really enjoyed reading this perspective.",
    "This is the stupidest thing I have ever read, you are an idiot!",
    "Thank you for sharing this information, very helpful.",
    "Go die in a hole you worthless piece of garbage!",
    "I agree with some points but respectfully disagree with others.",
    "What the hell is wrong with you, you complete moron?",
    "This is a well-researched and balanced piece, thank you.",
    "You people are all the same, dumb and useless garbage.",
    "I appreciate the time you took to write this.",
    "Shut up you idiot, nobody cares about your stupid opinion.",
]


def run_demo():
    print("=" * 70)
    print("  Toxic Comment Classifier — Demo")
    print("=" * 70)

    # Check if server is running
    try:
        resp = requests.get(f"{API_BASE}/health", timeout=5)
        server_up = resp.status_code == 200
    except Exception:
        server_up = False

    if server_up:
        print("\n[Server] Connected to running Flask server.\n")
        for i, comment in enumerate(SAMPLE_COMMENTS, 1):
            try:
                resp = requests.post(
                    f"{API_BASE}/predict",
                    json={"text": comment},
                    headers={"Content-Type": "application/json"},
                    timeout=10,
                )
                result = resp.json()
                label = result.get('prediction', 'N/A')
                conf = result.get('confidence', 0)
                emoji = "🚫" if label == "TOXIC" else "✓"
                print(f"  Comment {i}: [{emoji} {label}] (confidence: {conf:.2%})")
                print(f"    \"{comment[:60]}...\"")
            except Exception as e:
                print(f"  Comment {i}: ERROR — {e}")
            print()
    else:
        print("\n[Server] No running server found — testing via direct pipeline.\n")
        pipeline = ToxicCommentPipeline()
        pipeline.run()

        print("\n[Demo] Running predictions on sample comments:")
        print("-" * 70)
        for i, comment in enumerate(SAMPLE_COMMENTS, 1):
            result = pipeline.predict(comment)
            label = result['prediction']
            conf = result['confidence']
            emoji = "🚫" if label == "TOXIC" else "✓"
            print(f"\n  Comment {i}: [{emoji} {label}]  (confidence: {conf:.2%})")
            print(f"    \"{comment[:60]}...\"")

    print("\n" + "=" * 70)
    print("  Demo complete!")
    print("=" * 70)


if __name__ == '__main__':
    run_demo()
