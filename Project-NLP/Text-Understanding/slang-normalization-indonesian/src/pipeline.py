"""Pipeline: train + predict."""
from src.loader import load_data
from src.models import train, predict_with_model, normalize_text, load


def run_pipeline():
    slang, formal = load_data()
    print(f"Loaded {len(slang)} slang-formal pairs")
    vec, rf = train(slang, formal)
    print(f"Trained on {len(slang)} pairs")
    # Eval dictionary-only correctness
    correct_dict = 0
    for s, f in zip(slang, formal):
        out = normalize_text(s)
        if out == f:
            correct_dict += 1
    print(f"Dictionary accuracy: {correct_dict}/{len(slang)} = {correct_dict/len(slang):.3f}")


def normalize(text: str):
    vec, rf = load()
    return predict_with_model(text, vec, rf)


if __name__ == "__main__":
    run_pipeline()
