"""
Demo script for Cloud Instance SageMaker Predictor.
Runs predictions on sample data and prints formatted results.
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from src.models import CloudInstanceModel
from src.loader import load_data

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'cloud_instance.pkl')

def main():
    print("=" * 70)
    print("  CLOUD INSTANCE SAGEMAKER PREDICTOR — Demo")
    print("=" * 70)

    # Load model
    model = CloudInstanceModel(model_path=MODEL_PATH)
    if os.path.exists(MODEL_PATH):
        model.load()
        print(f"\n[OK] Model loaded from: models/cloud_instance.pkl")
    else:
        print("\n[!] No saved model — training from scratch...")
        from src.pipeline import Pipeline
        Pipeline().run()
        model = CloudInstanceModel(model_path=MODEL_PATH)
        model.load()

    # Load data
    X, y, features = load_data()
    print(f"[OK] Data loaded: {len(X)} records")

    # Demo predictions on 5 sample records
    print("\n" + "-" * 70)
    print(f"  {'#':<3} {'Actual CPU%':<13} {'Pred CPU%':<11} {'Actual Cost':<13} {'Pred Cost'}")
    print("-" * 70)

    for i in range(5):
        sample = X.iloc[[i]]
        actual_cpu = y.iloc[i]['cpu_utilization_pct']
        actual_cost = y.iloc[i]['cost_per_hour_usd']
        result = model.predict(sample)
        print(f"  {i+1:<3} {actual_cpu:<13.1f} {result['cpu_utilization_pct']:<11.2f} "
              f"${actual_cost:<12.4f} ${result['cost_per_hour_usd']:.4f}")

    # Summary
    all_cpu_preds = [model.predict(X.iloc[[i]])['cpu_utilization_pct'] for i in range(len(X))]
    all_cost_preds = [model.predict(X.iloc[[i]])['cost_per_hour_usd'] for i in range(len(X))]
    from sklearn.metrics import mean_absolute_error, r2_score
    cpu_mae = mean_absolute_error(y['cpu_utilization_pct'], all_cpu_preds)
    cpu_r2 = r2_score(y['cpu_utilization_pct'], all_cpu_preds)
    cost_mae = mean_absolute_error(y['cost_per_hour_usd'], all_cost_preds)
    cost_r2 = r2_score(y['cost_per_hour_usd'], all_cost_preds)

    print("-" * 70)
    print(f"\n  CPU Utilization — MAE: {cpu_mae:.2f}%, R²: {cpu_r2:.4f}")
    print(f"  Cost Prediction   — MAE: ${cost_mae:.4f}, R²: {cost_r2:.4f}")
    print(f"\n  Avg Predicted CPU: {sum(all_cpu_preds)/len(all_cpu_preds):.1f}%")
    print(f"  Avg Predicted Cost: ${sum(all_cost_preds)/len(all_cost_preds):.4f}/hr")
    print("\n" + "=" * 70)
    print("  Demo complete!")
    print("=" * 70)

if __name__ == '__main__':
    main()
