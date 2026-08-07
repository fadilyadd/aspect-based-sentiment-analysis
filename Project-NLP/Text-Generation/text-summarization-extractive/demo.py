#!/usr/bin/env python3
"""demo.py — Extractive Text Summarization"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.models import SummarizerModel
from src.pipeline import Pipeline


ARTICLES = [
    {
        "title": "Climate Change Impact on Agriculture",
        "text": (
            "Climate change poses significant challenges to global agriculture. "
            "Rising temperatures and shifting precipitation patterns disrupt traditional growing seasons. "
            "Extreme weather events such as droughts and floods cause crop failures worldwide. "
            "Scientists are developing drought-resistant crop varieties to address these challenges. "
            "Sustainable farming practices can help mitigate some of the negative effects. "
            "The economic impact of climate change on agriculture runs into billions of dollars annually."
        ),
    },
    {
        "title": "Artificial Intelligence in Healthcare",
        "text": (
            "Artificial intelligence is transforming the healthcare industry. "
            "Machine learning algorithms can now detect diseases from medical images with high accuracy. "
            "AI-powered diagnostic tools help doctors make more informed decisions. "
            "Electronic health records generate vast amounts of data that AI can analyze. "
            "Personalized medicine based on genetic data is becoming increasingly possible. "
            "However, concerns about data privacy and algorithmic bias remain important considerations."
        ),
    },
    {
        "title": "Remote Work Revolution",
        "text": (
            "The COVID-19 pandemic accelerated the adoption of remote work globally. "
            "Companies discovered that many jobs could be performed effectively from home. "
            "Video conferencing tools became essential for maintaining team collaboration. "
            "Remote work offers benefits such as reduced commuting time and increased flexibility. "
            "However, it also presents challenges including isolation and work-life balance issues. "
            "Hybrid work models are emerging as a popular compromise for many organizations."
        ),
    },
]


def main():
    print("=" * 62)
    print("  EXTRACTIVE TEXT SUMMARIZATION")
    print("  TF-IDF Sentence Scoring — Top-K Extraction")
    print("=" * 62)

    model = SummarizerModel(top_k=2)
    pipeline = Pipeline(model)

    texts = [a["text"] for a in ARTICLES]
    sentences_lists = []
    for a in ARTICLES:
        m = SummarizerModel()
        sents = m._tokenize(a["text"])
        sentences_lists.append(sents)

    metrics, results = pipeline.run(texts, sentences_lists)

    print(f"\n[Dataset]")
    print(f"  Articles        : {metrics['num_articles']}")
    print(f"  Avg sentences   : {metrics['avg_sentences_per_article']}")
    print(f"  Compression     : {metrics['compression_ratio']:.1%}")

    for i, r in enumerate(results):
        print(f"\n[Article {i+1}] {ARTICLES[i]['title']}")
        print(f"  {r['num_sentences']} sentences → {r['num_summary_sentences']} summary")
        for j, sent in enumerate(r["summary"]):
            print(f"    {j+1}. {sent[:80]}...")

    print(f"\n{'=' * 62}")
    print("  Run: python server.py")
    print("  API : POST http://localhost:6009/summarize")
    print(f"{'=' * 62}")


if __name__ == "__main__":
    main()
