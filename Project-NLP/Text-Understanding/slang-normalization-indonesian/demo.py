"""Demo: normalize sample slang sentences."""
from src.pipeline import normalize


def main():
    samples = [
        "gw mau ke sana skrg",
        "lo udah makan blm",
        "makasih bgt ya",
        "gpp santai aja",
        "knp lo galak bgt",
    ]
    for s in samples:
        result = normalize(s)
        print(f"  '{s}' -> '{result['formal_text']}'")
    print("\nDEMO OK")


if __name__ == "__main__":
    main()
