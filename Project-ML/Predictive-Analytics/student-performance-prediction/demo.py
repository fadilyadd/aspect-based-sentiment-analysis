#!/usr/bin/env python3
"""Demo: run student performance predictions (no server needed)."""
import pickle
import os

def main():
    if not os.path.exists("models/random_forest_model.pkl"):
        print("Models not found, running train.py first...")
        from src.pipeline import train
        train()

    with open("models/decision_tree_model.pkl", "rb") as f:
        dt_data = pickle.load(f)
    with open("models/random_forest_model.pkl", "rb") as f:
        rf_data = pickle.load(f)

    test_cases = [
        {"study_hours": 8.0, "sleep_hours": 7.5, "attendance": 95.0, "previous_grades": 85.0,
         "parental_education": 3, "internet_access": 1, "extracurricular": 2},
        {"study_hours": 2.0, "sleep_hours": 4.0, "attendance": 55.0, "previous_grades": 45.0,
         "parental_education": 0, "internet_access": 0, "extracurricular": 0},
        {"study_hours": 5.0, "sleep_hours": 6.0, "attendance": 75.0, "previous_grades": 65.0,
         "parental_education": 2, "internet_access": 1, "extracurricular": 1},
        {"study_hours": 1.0, "sleep_hours": 3.0, "attendance": 40.0, "previous_grades": 35.0,
         "parental_education": 0, "internet_access": 0, "extracurricular": 0},
        {"study_hours": 10.0, "sleep_hours": 8.0, "attendance": 100.0, "previous_grades": 95.0,
         "parental_education": 3, "internet_access": 1, "extracurricular": 3},
    ]

    print("\n=== Student Performance Prediction Demo ===\n")
    fc = rf_data["feature_cols"]
    for tc in test_cases:
        features = [[tc[c] for c in fc]]
        dt_pred = int(dt_data["model"].predict(features)[0])
        dt_prob = float(max(dt_data["model"].predict_proba(features)[0]))
        rf_pred = int(rf_data["model"].predict(features)[0])
        rf_prob = float(max(rf_data["model"].predict_proba(features)[0]))
        print(f"  study={tc['study_hours']}h, sleep={tc['sleep_hours']}h, "
              f"attendance={tc['attendance']}%, grades={tc['previous_grades']}%")
        print(f"    Decision Tree → {'PASS' if dt_pred else 'FAIL'} ({dt_prob:.2f})")
        print(f"    Random Forest → {'PASS' if rf_pred else 'FAIL'} ({rf_prob:.2f})")
        print()
    print("All demos passed.")


if __name__ == "__main__":
    main()
