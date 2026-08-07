import os, sys

sys.path.insert(0, os.path.dirname(__file__))
from loader import load_data
from models import WineQualityModel

class Pipeline:
    def __init__(self):
        self.X = None; self.y = None; self.feature_names = None
        self.model = None; self.metrics = None; self.stats = None

    def run(self):
        print("=" * 60)
        print("  WINE QUALITY CLASSIFICATION — Pipeline")
        print("=" * 60)

        # Load data
        self.X, self.y, self.feature_names = load_data()
        print(f"\n[1/3] Data loaded: {len(self.X)} records, {len(self.feature_names)} features")

        # Stats
        quality_counts = self.y.value_counts().sort_index()
        self.stats = {
            'total_samples': int(len(self.y)),
            'quality_distribution': {int(k): int(v) for k, v in quality_counts.to_dict().items()},
            'mean_quality': float(self.y.mean()),
            'feature_count': len(self.feature_names),
        }
        print(f"       Quality distribution: {dict(quality_counts)}")
        print(f"       Mean quality: {self.y.mean():.2f}")

        # Train
        self.model = WineQualityModel()
        self.metrics = self.model.train(self.X, self.y)
        print(f"\n[2/3] Model trained (Random Forest, 300 trees)")
        print(f"       Accuracy:      {self.metrics['accuracy']:.4f}")
        print(f"       Macro Precision: {self.metrics['macro_precision']:.4f}")
        print(f"       Macro Recall:    {self.metrics['macro_recall']:.4f}")
        print(f"       Macro F1:        {self.metrics['macro_f1']:.4f}")
        print(f"       Weighted F1:    {self.metrics['weighted_f1']:.4f}")

        # Save
        self.model.save()
        print(f"\n[3/3] Model saved → models/wine_quality.pkl")

        return {'metrics': self.metrics, 'stats': self.stats}

if __name__ == '__main__':
    p = Pipeline()
    result = p.run()
    print("\n" + "=" * 60)
    print("  Pipeline complete!")
    print("=" * 60)
