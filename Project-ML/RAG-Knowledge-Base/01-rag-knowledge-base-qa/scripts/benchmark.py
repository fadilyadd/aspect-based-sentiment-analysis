#!/usr/bin/env python3
"""
scripts/benchmark.py — Benchmark script for latency & retrieval quality.
Run: python scripts/benchmark.py
"""
import sys
import json
from pathlib import Path
from datetime import datetime
import statistics

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline import KnowledgeBaseQA
from src.config import SAMPLE_DOCUMENTS


EVAL_DATASET = [
    {
        "query": "Berapa hari hak cuti tahunan karyawan tetap?",
        "relevant_docs": ["policy_cuti"],
        "expected_keywords": ["12 hari kerja", "dua belas"],
    },
    {
        "query": "Berapa lama waktu review Pull Request?",
        "relevant_docs": ["panduan_code_review"],
        "expected_keywords": ["24 jam kerja"],
    },
    {
        "query": "Berapa stipend internet untuk karyawan remote?",
        "relevant_docs": ["panduan_remote_work"],
        "expected_keywords": ["Rp 500.000"],
    },
    {
        "query": "Jam berapa daily standup dilakukan?",
        "relevant_docs": ["panduan_remote_work"],
        "expected_keywords": ["09:30 WIB"],
    },
    {
        "query": "Apa kriteria merge Pull Request?",
        "relevant_docs": ["panduan_code_review"],
        "expected_keywords": ["automated tests passing", "80%", "approval"],
    },
    {
        "query": "Bagaimana proses pengajuan cuti?",
        "relevant_docs": ["policy_cuti"],
        "expected_keywords": ["14 hari kerja"],
    },
    {
        "query": "Berapa kapasitas ruang meeting Jupiter?",
        "relevant_docs": ["direktori_peralatan"],
        "expected_keywords": ["12 orang"],
    },
    {
        "query": "Siapa yang berhak kerja remote?",
        "relevant_docs": ["panduan_remote_work"],
        "expected_keywords": ["karyawan tetap"],
    },
    {
        "query": "Berapa lama maksimal pinjam peralatan?",
        "relevant_docs": ["direktori_peralatan"],
        "expected_keywords": ["2 minggu"],
    },
    {
        "query": "Bagaimana evaluasi kinerja karyawan remote?",
        "relevant_docs": ["panduan_remote_work"],
        "expected_keywords": ["output", "deliverable"],
    },
]


def main():
    print("=" * 60)
    print("  RAG Pipeline Benchmark")
    print("=" * 60)

    # Initialize pipeline
    print("\n[Setup] Loading pipeline...")
    qa = KnowledgeBaseQA()
    n_chunks = qa.load_documents(SAMPLE_DOCUMENTS)
    print(f"       Loaded {n_chunks} chunks\n")

    results = []
    latencies = []
    retrieval_precisions = []

    for i, item in enumerate(EVAL_DATASET, 1):
        query = item["query"]
        expected_keywords = item["expected_keywords"]
        relevant_docs = item["relevant_docs"]

        result = qa.ask(query)
        latencies.append(result.latency_ms)

        # Compute keyword match precision
        kw_matches = sum(
            1 for kw in expected_keywords if kw.lower() in result.answer.lower()
        )
        kw_precision = kw_matches / len(expected_keywords) if expected_keywords else 0.0
        retrieval_precisions.append(kw_precision)

        # Doc-level recall
        retrieved_doc_ids = [s["doc_id"] for s in result.sources]
        doc_recall = len(set(retrieved_doc_ids) & set(relevant_docs)) / len(relevant_docs)

        results.append({
            "query": query,
            "answer": result.answer,
            "latency_ms": result.latency_ms,
            "kw_precision": kw_precision,
            "doc_recall": doc_recall,
            "sources": [s["doc_id"] for s in result.sources],
            "confidence": result.confidence,
        })

        status = "✓" if kw_precision >= 0.5 else "✗"
        print(f"  {status} Q{i}: {query[:50]}...")
        print(f"       latency={result.latency_ms}ms  "
              f"kw_prec={kw_precision:.2f}  "
              f"doc_recall={doc_recall:.2f}")

    # Aggregate metrics
    mean_lat = statistics.mean(latencies)
    median_lat = statistics.median(latencies)
    mean_kw_prec = statistics.mean(retrieval_precisions)

    print(f"\n{'=' * 60}")
    print(f"  📊 AGGREGATE RESULTS")
    print(f"{'=' * 60}")
    print(f"  Questions:         {len(EVAL_DATASET)}")
    print(f"  Mean latency:     {mean_lat:.1f}ms")
    print(f"  Median latency:   {median_lat:.1f}ms")
    print(f"  Min latency:       {min(latencies)}ms")
    print(f"  Max latency:       {max(latencies)}ms")
    print(f"  Mean KW Precision: {mean_kw_prec:.2f}")
    print(f"  P50 latency:      {statistics.median(latencies):.0f}ms")
    print(f"  P95 latency:      {sorted(latencies)[int(len(latencies)*0.95)]:.0f}ms")

    # Save results
    output_dir = Path("benchmark_results")
    output_dir.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = output_dir / f"benchmark_{ts}.json"

    report = {
        "timestamp": datetime.now().isoformat(),
        "n_questions": len(EVAL_DATASET),
        "n_chunks": n_chunks,
        "mean_latency_ms": mean_lat,
        "median_latency_ms": median_lat,
        "mean_kw_precision": mean_kw_prec,
        "per_question": results,
    }

    output_file.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\n  💾 Results saved: {output_file}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
