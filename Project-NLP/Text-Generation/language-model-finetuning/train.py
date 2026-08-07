"""Train n-gram language model."""
from src.pipeline import run_pipeline


def main():
    mae = run_pipeline()
    print(f"\nFinal MAE: {mae:.4f}")


if __name__ == "__main__":
    main()