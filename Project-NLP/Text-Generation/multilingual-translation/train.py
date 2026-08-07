"""Train EN->ID dictionary translator."""
from src.pipeline import run_pipeline


def main():
    avg = run_pipeline()
    print(f"\nFinal avg token-overlap: {avg:.4f}")


if __name__ == "__main__":
    main()