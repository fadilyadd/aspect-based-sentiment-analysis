import os
from sklearn.metrics import f1_score, roc_auc_score, classification_report

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from src.loader import load_data, get_features_target
from src.models import save_model
from src.pipeline import build_preprocessor, build_pipeline


def main():
    print("=== Portfolio Risk Prediction — Training ===")
    df = load_data()
    print(f"Loaded {len(df)} samples")
    print(f'Classes: {df["risk_alert"].value_counts().to_dict()}')

    X_train, X_test, y_train, y_test = get_features_target(df)
    preprocessor = build_preprocessor()

    os.makedirs("models", exist_ok=True)

    # LogisticRegression
    lr_pipe = build_pipeline(preprocessor, LogisticRegression(max_iter=1000, random_state=42))
    lr_pipe.fit(X_train, y_train)
    save_model(lr_pipe, "models/logistic_regression.pkl")
    y_pred_lr = lr_pipe.predict(X_test)
    y_proba_lr = lr_pipe.predict_proba(X_test)[:, 1]
    print(f"LogisticRegression — F1: {f1_score(y_test, y_pred_lr, pos_label='high'):.4f}")
    print(f"LogisticRegression — ROC-AUC: {roc_auc_score(y_test, y_proba_lr):.4f}")
    print(classification_report(y_test, y_pred_lr))

    # RandomForest
    rf_pipe = build_pipeline(preprocessor, RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
    rf_pipe.fit(X_train, y_train)
    save_model(rf_pipe, "models/random_forest.pkl")
    y_pred_rf = rf_pipe.predict(X_test)
    y_proba_rf = rf_pipe.predict_proba(X_test)[:, 1]
    print(f"RandomForest — F1: {f1_score(y_test, y_pred_rf, pos_label='high'):.4f}")
    print(f"RandomForest — ROC-AUC: {roc_auc_score(y_test, y_proba_rf):.4f}")
    print(classification_report(y_test, y_pred_rf))
    print("Models saved to models/")


if __name__ == "__main__":
    main()
