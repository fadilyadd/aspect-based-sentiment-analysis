"""Demo: sentence similarity."""
from src.pipeline import predict_pairs


def main():
    pairs = [
        ("the sky is cloudy today", "today the sky has clouds"),
        ("i love eating pizza", "the car drives fast"),
        ("classical music is soothing", "music soothes the soul"),
        ("the band played tonight", "concert was sold out"),
    ]
    results = predict_pairs(pairs)
    for r in results:
        print(f"sim={r['similarity']:.3f}  {r['sentence1']} <-> {r['sentence2']}")
    print("\nDEMO OK")


if __name__ == "__main__":
    main()
