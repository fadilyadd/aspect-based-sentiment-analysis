import os
from sklearn.metrics import accuracy_score, classification_report

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from src.loader import load_data, get_features_target
from src.models import save_model
from src.pipeline import build_preprocessor, build_pipeline


def main():
    print("=== Skin Lesion Classification — Training ===")
    df = load_data()
    print(f"Loaded {len(df)} samples")
    print(f'Classes: {df["lesion_type"].value_counts().to_dict()}')

    X_train, X_test, y_train, y_test = get_features_target(df)
    preprocessor = build_preprocessor()

    os.makedirs("models", exist_ok=True)

    # SVM
    svm_pipe = build_pipeline(preprocessor, SVC(kernel="rbf", probability=True, random_state=42))
    svm_pipe.fit(X_train, y_train)
    save_model(svm_pipe, "models/svm.pkl")
    y_pred_svm = svm_pipe.predict(X_test)
    print(f"\nSVM Accuracy: {accuracy_score(y_test, y_pred_svm):.4f}")
    print(classification_report(y_test, y_pred_svm))

    # RandomForest
    rf_pipe = build_pipeline(preprocessor, RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
    rf_pipe.fit(X_train, y_train)
    save_model(rf_pipe, "models/random_forest.pkl")
    y_pred_rf = rf_pipe.predict(X_test)
    print(f"RandomForest Accuracy: {accuracy_score(y_test, y_pred_rf):.4f}")
    print(classification_report(y_test, y_pred_rf))
    print("Models saved to models/")


if __name__ == "__main__":
    main()
