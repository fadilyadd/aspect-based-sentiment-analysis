"""Train hate speech classifier."""
from src.pipeline import run_pipeline


def main():
    acc, f1 = run_pipeline()
    print(f"\nFinal accuracy: {acc:.4f}, hate F1: {f1:.4f}")


if __name__ == "__main__":
    main()