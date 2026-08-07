"""Demo: correct a sample misspelled sentence."""
from src.pipeline import correct


def main():
    samples = [
        "I havv a dreem",
        "She is beutiful",
        "The qick brown fox jumps",
        "I dont undrstand",
    ]
    for s in samples:
        out = correct(s)
        print(f"  '{s}' -> '{out}'")
    print("\nDEMO OK")


if __name__ == "__main__":
    main()
