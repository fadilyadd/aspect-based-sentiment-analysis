"""Demo: extract top-5 keywords from sample documents."""
from src.pipeline import predict


def main():
    samples = [
        "software developer code algorithm machine learning data cloud system",
        "doctor patient medicine hospital treatment disease clinic health vaccine surgery",
        "market stock company revenue profit investor trade growth capital merger",
        "team game score player match tournament coach win league championship",
        "movie music actor film concert show celebrity song album performance",
    ]
    results = predict(samples, top_k=5)
    for i, kws in enumerate(results):
        print(f"doc{i}: {kws}")
    print("\nDEMO OK")


if __name__ == "__main__":
    main()