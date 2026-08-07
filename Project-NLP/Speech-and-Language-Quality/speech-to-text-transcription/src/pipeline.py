"""Pipeline: train + predict."""
from src.loader import load_data
from src.models import train, predict_text, load
from sklearn.model_selection import train_test_split


def run_pipeline():
    X, y = load_data()
    print(f"Loaded {len(X)} audio samples, {X.shape[1]} features, {len(set(y))} classes")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    rf = train(X_tr, y_tr)
    acc = rf.score(X_te, y_te)
    print(f"Test accuracy: {acc:.3f}")


def transcribe(features: list[float]):
    rf = load()
    return predict_text(rf, features)


if __name__ == "__main__":
    run_pipeline()
