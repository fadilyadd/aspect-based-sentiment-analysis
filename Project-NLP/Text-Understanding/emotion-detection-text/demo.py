"""Demo: predict emotions for sample texts."""
from src.pipeline import predict


def main():
    samples = [
        "I feel really happy about this wonderful news",
        "I am so angry and furious about what happened",
        "I am scared and terrified of the dark",
        "This is quite sad and disappointing news",
        "What a neutral report with factual information",
    ]
    results = predict(samples)
    for r in results:
        print(f"[{r['emotion']} {r['confidence']}] {r['text_preview']}")
    print("\nDEMO OK")


if __name__ == "__main__":
    main()