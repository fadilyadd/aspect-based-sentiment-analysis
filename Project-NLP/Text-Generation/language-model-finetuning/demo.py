"""Demo: evaluate perplexity on sample prompt-completion pairs."""
from src.pipeline import predict


def main():
    pairs = [
        {"prompt": "The weather today is", "completion": "it will be a great day."},
        {"prompt": "I want to learn how to", "completion": "complete this task easily."},
        {"prompt": "Please help me find the", "completion": "best available option now."},
        {"prompt": "What is the best way to", "completion": "achieve our goals quickly."},
        {"prompt": "Can you explain why the", "completion": "sky turns dark tonight."},
    ]
    results = predict(pairs)
    for r in results:
        print(f"ppl={r['perplexity_score']:5.2f}  | {r['prompt']} {r['completion']}")
    print("\nDEMO OK")


if __name__ == "__main__":
    main()