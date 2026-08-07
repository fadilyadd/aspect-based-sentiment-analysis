import os, sys

sys.path.insert(0, os.path.dirname(__file__))
from loader import load_data
from models import CloudInstanceModel

class Pipeline:
    def __init__(self):
        self.X = None; self.y = None; self.feature_names = None
        self.model = None; self.metrics = None; self.stats = None

    def run(self):
        print("=" * 60)
        print("  CLOUD INSTANCE SAGEMAKER — Pipeline")
        print("=" * 60)

        # Load data
        self.X, self.y, self.feature_names = load_data()
        print(f"\n[1/3] Data loaded: {len(self.X)} records, {len(self.feature_names)} features")

        # Stats
        self.stats = {
            'total_samples': int(len(self.y)),
            'feature_count': len(self.feature_names),
            'cpu_mean': float(self.y['cpu_utilization_pct'].mean()),
            'cpu_std': float(self.y['cpu_utilization_pct'].std()),
            'cost_mean': float(self.y['cost_per_hour_usd'].mean()),
            'cost_std': float(self.y['cost_per_hour_usd'].std()),
        }
        print(f"       CPU utilization: mean={self.stats['cpu_mean']:.1f}%, std={self.stats['cpu_std']:.1f}%")
        print(f"       Cost per hour: mean=${self.stats['cost_mean']:.4f}, std=${self.stats['cost_std']:.4f}")

        # Train
        self.model = CloudInstanceModel()
        self.metrics = self.model.train(self.X, self.y)
        print(f"\n[2/3] Model trained (LightGBM x2 — CPU + Cost)")
        print(f"       CPU MAE:    {self.metrics['cpu_mae']:.4f}")
        print(f"       CPU RMSE:   {self.metrics['cpu_rmse']:.4f}")
        print(f"       CPU R²:     {self.metrics['cpu_r2']:.4f}")
        print(f"       Cost MAE:   {self.metrics['cost_mae']:.4f}")
        print(f"       Cost RMSE:  {self.metrics['cost_rmse']:.4f}")
        print(f"       Cost R²:    {self.metrics['cost_r2']:.4f}")

        # Save
        self.model.save()
        print(f"\n[3/3] Model saved → models/cloud_instance.pkl")

        return {'metrics': self.metrics, 'stats': self.stats}

if __name__ == '__main__':
    p = Pipeline()
    result = p.run()
    print("\n" + "=" * 60)
    print("  Pipeline complete!")
    print("=" * 60)
