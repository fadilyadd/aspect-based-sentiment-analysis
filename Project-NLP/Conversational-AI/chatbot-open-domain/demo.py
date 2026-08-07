"""Demo chatbot responses."""
from src.pipeline import predict_queries


def main():
    samples = [
        "hello there",
        "thanks for the help",
        "tell me a joke please",
        "what is the weather like",
        "goodbye",
    ]
    results = predict_queries(samples)
    for r in results:
        print(f"  Q: {r['user_query']}")
        print(f"     -> [{r['intent']}] {r['bot_response']} (score={r['score']})")
    print("\nDEMO OK")


if __name__ == "__main__":
    main()