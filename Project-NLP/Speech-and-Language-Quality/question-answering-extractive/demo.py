"""Demo: extractive QA."""
from src.pipeline import predict_qa


def main():
    pairs = [
        {"context": "Jakarta is the capital of Indonesia. It is located on the island of Java.",
         "question": "What is the capital of Indonesia?"},
        {"context": "Python was created by Guido van Rossum. It is widely used for data science.",
         "question": "Who created Python?"},
        {"context": "The Eiffel Tower stands at 330 meters. It was built in 1889 in Paris.",
         "question": "How tall is the Eiffel Tower?"},
        {"context": "Albert Einstein was born in 1879 in Germany. He developed the theory of relativity.",
         "question": "When was Einstein born?"},
    ]
    results = predict_qa(pairs)
    for r in results:
        print(f"Q: {r['question']}")
        print(f"A: {r['answer']}")
    print("\nDEMO OK")


if __name__ == "__main__":
    main()
