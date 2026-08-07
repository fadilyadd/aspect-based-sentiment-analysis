"""Demo ABSA on sample reviews."""
from src.pipeline import predict_texts


def main():
    samples = [
        "the food was amazing . the service was slow . the ambiance was cozy . the price was affordable",
        "the staff was rude . the dish was cold . the atmosphere was noisy . the bill was overpriced",
        "the menu was okay . the waiter was friendly . the decor was normal . the cost was standard",
        "the taste was excellent . the server was polite . the music was great . the value was good",
        "the meal was stale . the manager was awful . the lighting was bad . the charge was expensive",
    ]
    results = predict_texts(samples)
    for r in results:
        print(f"\n{r['text_preview']}")
        for aspect, info in r["aspects"].items():
            print(f"  {aspect}: {info['sentiment']} ({info['confidence']})")
    print("\nDEMO OK")


if __name__ == "__main__":
    main()