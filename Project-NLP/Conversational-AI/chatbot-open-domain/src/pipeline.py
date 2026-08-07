"""Pipeline: train + predict."""
from src.loader import load_data
from src.models import train, predict, load


def run_pipeline():
    df = load_data()
    print(f"Loaded {len(df)} query-response pairs ({df['intent'].nunique()} intents)")
    train(df)
    print("Index built.")
    samples = df["user_query"].head(5).tolist()
    results = predict(load()[0], load()[1], samples)
    for r in results:
        print(f"  Q: {r['user_query']} -> [{r['intent']}] {r['bot_response']} (score={r['score']})")


def predict_queries(queries):
    vec, idx = load()
    return predict(vec, idx, queries)


if __name__ == "__main__":
    run_pipeline()