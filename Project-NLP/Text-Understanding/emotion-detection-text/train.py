"""Train emotion detection model."""
from src.pipeline import run_pipeline


def main():
    acc = run_pipeline()
    print(f"\nFinal test accuracy: {acc:.4f}")


if __name__ == "__main__":
    main()