"""Train speech-to-text classifier on synthetic mfcc features."""
from src.pipeline import run_pipeline


def main():
    print("Training speech-to-text classifier...")
    run_pipeline()


if __name__ == "__main__":
    main()
