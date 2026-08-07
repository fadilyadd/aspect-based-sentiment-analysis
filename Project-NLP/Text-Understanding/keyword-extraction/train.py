"""Train keyword extraction model."""
from src.pipeline import run_pipeline


def main():
    prec = run_pipeline()
    print(f"\nFinal precision@5: {prec:.4f}")


if __name__ == "__main__":
    main()