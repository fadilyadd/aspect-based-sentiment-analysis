import os
from sklearn.metrics import classification_report

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from src.loader import load_data, get_features_target
from src.models import save_model
from src.pipeline import build_preprocessor, build_pipeline


def main():
    print("=== Music Mood Classification — Training ===")
    df = load_data()
    print(f"Loaded {len(df)} samples")
    print(f'Classes: {df["mood"].value_counts().to_dict()}')

    X_train, X_test, y_train, y_test = get_features_target(df)
    preprocessor = build_preprocessor()

    os.makedirs("models", exist_ok=True)

    # RandomForest
    rf_pipe = build_pipeline(preprocessor, RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
    rf_pipe.fit(X_train, y_train)
    save_model(rf_pipe, "models/random_forest.pkl")
    y_pred_rf = rf_pipe.predict(X_test)
    print(f"\nRandomForest Classification Report:")
    print(classification_report(y_test, y_pred_rf))

    # GradientBoosting
    gb_pipe = build_pipeline(preprocessor, GradientBoostingClassifier(n_estimators=100, random_state=42))
    gb_pipe.fit(X_train, y_train)
    save_model(gb_pipe, "models/gradient_boosting.pkl")
    y_pred_gb = gb_pipe.predict(X_test)
    print(f"GradientBoosting Classification Report:")
    print(classification_report(y_test, y_pred_gb))
    print("Models saved to models/")


if __name__ == "__main__":
    main()
