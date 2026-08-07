from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


class Pipeline:
    def __init__(self, model):
        self.model = model

    def run(self, texts, sentence_lists):
        """Evaluate summarization on the loaded articles."""
        self.model.train(texts, sentence_lists)

        results = []
        for text, sentences in zip(texts, sentence_lists):
            summary = self.model.summarize(text)
            results.append({
                "text": text,
                "sentences": sentences,
                "summary": summary,
                "num_sentences": len(sentences),
                "num_summary_sentences": len(summary),
            })

        metrics = {
            "num_articles": len(texts),
            "avg_sentences_per_article": round(
                sum(r["num_sentences"] for r in results) / len(results), 2
            ),
            "compression_ratio": round(
                sum(r["num_summary_sentences"] for r in results)
                / max(sum(r["num_sentences"] for r in results), 1),
                4
            ),
        }

        return metrics, results
