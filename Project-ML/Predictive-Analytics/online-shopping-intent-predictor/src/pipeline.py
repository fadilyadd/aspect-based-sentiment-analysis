import os, sys, numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from loader import load_data
from models import ShoppingIntentModel

class Pipeline:
    def __init__(self):
        self.X = None; self.y = None; self.feature_names = None
        self.model = None; self.metrics = None; self.stats = None

    def run(self):
        print("=" * 60)
        print("  ONLINE SHOPPING INTENT PREDICTOR — Pipeline")
        print("=" * 60)

        # Load data
        self.X, self.y, self.feature_names = load_data()
        print(f"\n[1/3] Data loaded: {len(self.X)} records, {len(self.feature_names)} features")

        # Stats
        self.stats = {
            'total_samples': int(len(self.y)),
            'positive_rate': float(self.y.mean()),
            'feature_count': len(self.feature_names),
            'class_0': int((self.y == 0).sum()),
            'class_1': int((self.y == 1).sum()),
        }
        print(f"       Class distribution: 0={self.stats['class_0']}, 1={self.stats['class_1']} "
              f"({self.stats['positive_rate']:.1%} purchase rate)")

        # Train
        self.model = ShoppingIntentModel()
        self.metrics = self.model.train(self.X, self.y)
        print(f"\n[2/3] Model trained (LightGBM)")
        print(f"       Accuracy:  {self.metrics['accuracy']:.4f}")
        print(f"       Precision: {self.metrics['precision']:.4f}")
        print(f"       Recall:    {self.metrics['recall']:.4f}")
        print(f"       F1 Score:  {self.metrics['f1']:.4f}")
        print(f"       ROC AUC:   {self.metrics['roc_auc']:.4f}")

        # Save
        self.model.save()
        print(f"\n[3/3] Model saved → models/shopping_intent.pkl")

        return {'metrics': self.metrics, 'stats': self.stats}

if __name__ == '__main__':
    p = Pipeline()
    result = p.run()
    print("\n" + "=" * 60)
    print("  Pipeline complete!")
    print("=" * 60)
