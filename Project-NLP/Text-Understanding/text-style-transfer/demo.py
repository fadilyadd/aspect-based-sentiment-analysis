"""Demo: style transfer."""
from src.pipeline import predict_texts


def main():
    items = [
        {"text": "yo can you help me out with this thing asap?", "target_style": "formal"},
        {"text": "I would like to request your assistance regarding this matter.", "target_style": "informal"},
        {"text": "thanks for the quick response btw", "target_style": "formal"},
        {"text": "Please find the attached document for your review.", "target_style": "informal"},
    ]
    results = predict_texts(items)
    for r in results:
        print(f"[{r['target_style']}] {r['original']}")
        print(f"  => {r['transformed']}")
    print("\nDEMO OK")


if __name__ == "__main__":
    main()
