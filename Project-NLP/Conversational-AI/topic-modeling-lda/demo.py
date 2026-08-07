"""Demo: load model and predict topics on sample texts."""
from src.pipeline import predict


def main():
    samples = [
        "software developer writes code for cloud system",
        "doctor treats patient at hospital with medicine",
        "stock market growth drives company revenue",
        "team wins match in tournament",
        "movie actor performs in film show",
    ]
    results = predict(samples)
    for r in results:
        print(f"[{r['dominant_topic']}] {r['text_preview']}")
        print(f"  dist: {r['distribution']}")
    print("\nDEMO OK")


if __name__ == "__main__":
    main()
