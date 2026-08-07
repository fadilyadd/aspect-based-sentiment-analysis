"""Train spelling correction dictionary."""
from src.pipeline import run_pipeline


def main():
    print("Building spelling correction dictionary...")
    run_pipeline()


if __name__ == "__main__":
    main()
