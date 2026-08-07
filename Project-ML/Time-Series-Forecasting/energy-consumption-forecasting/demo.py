"""Demo script for energy consumption forecasting."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.pipeline import Pipeline
import numpy as np

# Default feature order from loader
DEFAULT_FEATURES = [
    "Global_reactive_power", "Voltage", "Global_intensity",
    "Sub_metering_1", "Sub_metering_2", "Sub_metering_3",
    "hour", "day_of_week", "month",
]


def main():
    print("=" * 60)
    print("Energy Consumption Forecasting — Demo")
    print("=" * 60)

    pipeline = Pipeline(data_dir="data", models_dir="models", n_samples=50000)
    metrics = pipeline.run()

    # Load model for inference demo
    from src.models import EnergyModel
    model = EnergyModel(model_path="models/energy_model.pkl")
    model.load()

    # Sample predictions
    print("\n" + "=" * 60)
    print("Sample Predictions")
    print("=" * 60)
    print(f"{'#':<5} {'Actual (kW)':<15} {'Predicted (kW)':<18} {'Error':<10}")
    print("-" * 50)

    for i in range(min(10, len(pipeline.y_test))):
        actual = pipeline.y_test[i]
        pred = model.predict(pipeline.X_test[i:i+1])[0]
        err = abs(pred - actual)
        print(f"{i+1:<5} {actual:<15.4f} {pred:<18.4f} {err:<10.4f}")

    print(f"\nOverall Test R² : {metrics['test_r2']:.4f}")
    print(f"Overall Test RMSE: {metrics['test_rmse']:.4f}")
    print(f"Overall Test MAE : {metrics['test_mae']:.4f}")

    print("\nDemo complete!")


if __name__ == "__main__":
    main()
