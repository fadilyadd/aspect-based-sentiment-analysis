"""Demo: EN->ID transliteration."""
from src.pipeline import predict_words


def main():
    words = ["javascript", "python", "database", "algorithm", "server", "browser"]
    results = predict_words(words)
    for r in results:
        print(f"{r['english']} -> {r['indonesian']}")
    print("\nDEMO OK")


if __name__ == "__main__":
    main()
