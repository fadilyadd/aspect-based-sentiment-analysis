"""Demo: recognize intent on sample multilingual queries."""
from src.pipeline import recognize


def main():
    samples = [
        "halo saya mau pesan tiket",
        "hello i want to book",
        "bonjour je voudrais reserver",
        "muchas gracias por todo",
    ]
    results = recognize(samples)
    for r in results:
        print(f"  [{r['language']}/{r['intent']}] '{r['query']}' (intent_conf={r['intent_confidence']}, lang_conf={r['language_confidence']})")
    print("\nDEMO OK")


if __name__ == "__main__":
    main()