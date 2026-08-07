#!/usr/bin/env python3
"""Demo: run demand forecasting predictions (no server needed)."""
import pickle
import os

def main():
    if not os.path.exists("models/random_forest_model.pkl"):
        print("Models not found, running train.py first...")
        from src.pipeline import train
        train()

    with open("models/linear_regression_model.pkl", "rb") as f:
        lr_data = pickle.load(f)
    with open("models/random_forest_model.pkl", "rb") as f:
        rf_data = pickle.load(f)

    test_cases = [
        {"store_id": 1, "day_of_week": 3, "month": 7, "is_holiday": 0, "promotion": 0, "competitor_price": 25.0},
        {"store_id": 5, "day_of_week": 6, "month": 12, "is_holiday": 1, "promotion": 1, "competitor_price": 15.0},
        {"store_id": 10, "day_of_week": 0, "month": 1, "is_holiday": 0, "promotion": 1, "competitor_price": 30.0},
        {"store_id": 3, "day_of_week": 4, "month": 9, "is_holiday": 0, "promotion": 0, "competitor_price": 40.0},
        {"store_id": 8, "day_of_week": 5, "month": 11, "is_holiday": 1, "promotion": 1, "competitor_price": 10.0},
    ]

    print("\n=== Demand Forecasting Demo ===\n")
    fc = rf_data["feature_cols"]
    for tc in test_cases:
        features = [[tc[c] for c in fc]]
        lr_pred = float(lr_data["model"].predict(features)[0])
        rf_pred = float(rf_data["model"].predict(features)[0])
        print(f"  Store={tc['store_id']}, dow={tc['day_of_week']}, month={tc['month']}, "
              f"holiday={tc['is_holiday']}, promo={tc['promotion']}")
        print(f"    Linear Reg:   ${lr_pred:,.1f}")
        print(f"    Random Forest: ${rf_pred:,.1f}")
        print()
    print("All demos passed.")


if __name__ == "__main__":
    main()
