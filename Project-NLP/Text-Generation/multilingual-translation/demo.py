"""Demo: translate sample English sentences to Indonesian."""
from src.pipeline import predict


def main():
    samples = [
        "hello how are you today",
        "thank you very much for the help",
        "i want to learn the indonesian language",
        "good morning my friend",
        "please give me the book",
    ]
    results = predict(samples)
    for r in results:
        print(f"EN: {r['text_preview']}")
        print(f"ID: {r['translation']}\n")
    print("DEMO OK")


if __name__ == "__main__":
    main()