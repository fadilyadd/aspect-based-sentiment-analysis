"""Demo legal doc classifier."""
from src.pipeline import predict_docs


def main():
    samples = [
        "party obligation consideration performance breach warranty",
        "shall compliance authority provision enforce penalty directive",
        "court plaintiff defendant judgment appeal evidence testimony",
        "consensus mutual hereby whereas undersigned covenant",
        "obligation warranty indemnity term performance consideration",
    ]
    results = predict_docs(samples)
    for r in results:
        print(f"  [{r['category']}] ({r['confidence']}) {r['text_preview']}")
    print("\nDEMO OK")


if __name__ == "__main__":
    main()