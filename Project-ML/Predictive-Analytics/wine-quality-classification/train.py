"""
Training script for Wine Quality Classification.
Saves model to models/wine_quality.pkl and logs metrics.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.pipeline import Pipeline

if __name__ == '__main__':
    p = Pipeline()
    result = p.run()
    print("\nTraining complete. Metrics:")
    for k, v in result['metrics'].items():
        print(f"  {k}: {v:.4f}")
