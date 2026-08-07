#!/usr/bin/env python3
"""Demo script for the fake news detector API."""
import os
import sys
import json
import requests

sys.path.insert(0, os.path.dirname(__file__))
from src.pipeline import FakeNewsPipeline

API_BASE = "http://localhost:6004"

SAMPLE_ARTICLES = [
    {
        "title": "Scientists at Harvard publish peer-reviewed study linking vitamin D to immune function",
        "text": "A comprehensive study published in the New England Journal of Medicine has found strong evidence that vitamin D supplementation plays a critical role in supporting immune function. The randomized controlled trial, conducted over 18 months with 5,000 participants, showed a statistically significant reduction in respiratory infections among those with adequate vitamin D levels. Lead researcher Dr. Sarah Chen noted that the findings support current public health recommendations for vitamin D intake.",
    },
    {
        "title": "EXPOSED: The shocking truth about vaccines that Big Pharma doesn't want you to know!",
        "text": "BREAKING NEWS: Secret documents have been leaked revealing that vaccines contain dangerous chemicals that cause autism in children. Sources close to the pharmaceutical industry say the cover-up has been going on for decades. Share this article before they delete it! You won't believe what Big Pharma has been hiding from the public. The mainstream media refuses to cover this story.",
    },
    {
        "title": "Federal Reserve raises interest rates by 25 basis points amid inflation concerns",
        "text": "The Federal Reserve announced on Wednesday that it would raise its benchmark interest rate by 25 basis points, bringing it to a range of 5.25-5.50 percent. The decision comes amid ongoing concerns about inflation, which remains above the Fed's 2 percent target. Fed Chair Jerome Powell stated that the central bank remains committed to achieving price stability while minimizing the impact on employment.",
    },
    {
        "title": "URGENT: Aliens have arrived and the government is hiding it from everyone!",
        "text": "INCREDIBLE BREAKING: UFOs have been spotted all over the world and the government knows the truth but is keeping it secret from the American people! Top secret sources confirm that extraterrestrial life has made contact with Earth. This is the biggest story of the century and nobody is talking about it. Wake up people!",
    },
]


def run_demo():
    print("=" * 70)
    print("  Fake News Detector — Demo")
    print("=" * 70)

    # Check if server is running
    try:
        resp = requests.get(f"{API_BASE}/health", timeout=5)
        server_up = resp.status_code == 200
    except requests.exceptions.ConnectionError:
        server_up = False

    if server_up:
        print("\n[Server] Connected to running Flask server.\n")
        for i, article in enumerate(SAMPLE_ARTICLES, 1):
            try:
                resp = requests.post(
                    f"{API_BASE}/predict",
                    json=article,
                    headers={"Content-Type": "application/json"},
                    timeout=10,
                )
                result = resp.json()
                label = result.get('prediction', 'N/A')
                conf = result.get('confidence', 0)
                print(f"  Article {i}: [{label}] (confidence: {conf:.2%})")
                print(f"    Title: {article['title'][:70]}...")
            except Exception as e:
                print(f"  Article {i}: ERROR — {e}")
            print()
    else:
        print("\n[Server] No running server found — testing via direct pipeline.\n")
        pipeline = FakeNewsPipeline()
        pipeline.run()

        print("\n[Demo] Running predictions on sample articles:")
        print("-" * 70)
        for i, article in enumerate(SAMPLE_ARTICLES, 1):
            result = pipeline.predict(article['title'], article['text'])
            label = result['prediction']
            conf = result['confidence']
            status = "✓ FAKE" if label == "FAKE" else "○ REAL"
            print(f"\n  Article {i}: {status}  (confidence: {conf:.2%})")
            print(f"    Title: {article['title'][:70]}...")
            print(f"    Verdict: This appears to be {label} news.")

    print("\n" + "=" * 70)
    print("  Demo complete!")
    print("=" * 70)


if __name__ == '__main__':
    run_demo()
