"""Pipeline: train + score + predict."""
from src.loader import generate_pairs
from src.models import train, predict, rmse


def run_pipeline():
    s1, s2, scores = generate_pairs()
    print(f"Loaded {len(s1)} sentence pairs")
    train(s1, s2, scores)
    print("Trained similarity regressor")
    err = rmse(s1, s2, scores)
    print(f"RMSE: {err}")
    samples = list(zip(s1[:5], s2[:5]))
    for a, b in samples:
        r = predict([a], [b])[0]
        print(f"  sim={r['similarity']:.3f}  {a[:40]} <-> {b[:40]}")


def predict_pairs(pairs: list[tuple[str, str]]):
    s1 = [p[0] for p in pairs]; s2 = [p[1] for p in pairs]
    return predict(s1, s2)


if __name__ == "__main__":
    run_pipeline()
