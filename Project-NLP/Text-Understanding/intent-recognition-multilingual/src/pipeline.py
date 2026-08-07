"""Pipeline: train + evaluate + predict."""
from sklearn.model_selection import train_test_split
import numpy as np
from src.loader import load_data
from src.models import train, predict, accuracy_per_output, load


def run_pipeline():
    queries, intents, languages = load_data()
    print(f"Loaded {len(queries)} multilingual queries")
    X_train_q, X_test_q, y_train_i, y_test_i, y_train_l, y_test_l = train_test_split(
        queries, intents, languages, test_size=0.2, random_state=42
    )
    vec, rf = train(X_train_q, y_train_i, y_train_l)
    X_test = vec.transform(X_test_q)
    Y_true = np.column_stack([y_test_i, y_test_l])
    accs = accuracy_per_output(rf, X_test, Y_true)
    print(f"Intent accuracy: {accs['intent_accuracy']}")
    print(f"Language accuracy: {accs['language_accuracy']}")


def recognize(queries: list[str]):
    vec, rf = load()
    return predict(queries, vec, rf)


if __name__ == "__main__":
    run_pipeline()