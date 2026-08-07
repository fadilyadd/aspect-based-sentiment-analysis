#!/usr/bin/env python3
"""demo.py — Drug Consumption Classification"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.pipeline import run


def main():
    print("=" * 52)
    print("  DRUG CONSUMPTION CLASSIFICATION")
    print("  Personality Traits → Drug Use Risk")
    print("=" * 52)

    result = run()
    m = result["metrics"]
    s = result["stats"]

    print(f"\n[Dataset]")
    print(f"  Samples   : {s['n_samples']}")
    print(f"  Features  : {s['n_features']}")

    print(f"\n[Best Model — Drug Consumption Risk]")
    print(f"  Train Accuracy : {m['train_accuracy']:.1%}")
    print(f"  Test Accuracy  : {m['test_accuracy']:.1%}")
    print(f"  Test F1        : {m['test_f1']:.1%}")
    print(f"  Test Precision : {m['test_precision']:.1%}")
    print(f"  Test Recall    : {m['test_recall']:.1%}")

    print(f"\n[Top 5 Risk Drivers]")
    fi = m["feature_importance"]
    sorted_fi = sorted(fi.items(), key=lambda x: x[1], reverse=True)
    for name, imp in sorted_fi[:5]:
        bar = "█" * int(imp * 40)
        print(f"  {name:<25} {bar} {imp:.3f}")

    print(f"\n{'=' * 52}")
    print("  Run: python server.py")
    print(f"{'=' * 52}")


if __name__ == "__main__":
    main()
