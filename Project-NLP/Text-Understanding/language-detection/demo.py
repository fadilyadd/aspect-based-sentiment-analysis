#!/usr/bin/env python3
"""Demo script for the language detection API."""
import os
import sys
import requests

sys.path.insert(0, os.path.dirname(__file__))
from src.pipeline import LanguageDetectionPipeline

API_BASE = "http://localhost:6005"

SAMPLE_TEXTS = [
    "The quick brown fox jumps over the lazy dog.",
    "Bonjour tout le monde, comment allez-vous aujourd'hui?",
    "Hola mundo, cómo estás hoy? Buenas noches.",
    "こんにちは世界、今日はお元気ですか？",
    "Привет мир, как дела сегодня?",
    "Hola bom dia! O tempo está muito bonito hoje.",
    "Die Sonne scheint heute sehr hell am Himmel.",
    "Ciao mondo, come stai oggi? Fa molto caldo.",
]


def run_demo():
    print("=" * 70)
    print("  Language Detection — Demo")
    print("=" * 70)

    # Check if server is running
    try:
        resp = requests.get(f"{API_BASE}/health", timeout=5)
        server_up = resp.status_code == 200
    except Exception:
        server_up = False

    if server_up:
        print("\n[Server] Connected to running Flask server.\n")
        for i, text in enumerate(SAMPLE_TEXTS, 1):
            try:
                resp = requests.post(
                    f"{API_BASE}/detect",
                    json={"text": text},
                    headers={"Content-Type": "application/json"},
                    timeout=10,
                )
                result = resp.json()
                lang = result.get('language', 'N/A')
                conf = result.get('confidence', 0)
                print(f"  Text {i}: [{lang}] (confidence: {conf:.2%})")
                print(f"    \"{text[:60]}...\"")
            except Exception as e:
                print(f"  Text {i}: ERROR — {e}")
            print()
    else:
        print("\n[Server] No running server found — testing via direct pipeline.\n")
        pipeline = LanguageDetectionPipeline()
        pipeline.run()

        print("\n[Demo] Running predictions on sample texts:")
        print("-" * 70)
        for i, text in enumerate(SAMPLE_TEXTS, 1):
            result = pipeline.predict(text)
            lang = result['language']
            conf = result['confidence']
            print(f"\n  Text {i}: Detected [{lang}]  (confidence: {conf:.2%})")
            print(f"    \"{text[:60]}...\"")

    print("\n" + "=" * 70)
    print("  Demo complete!")
    print("=" * 70)


if __name__ == '__main__':
    run_demo()
