"""Demo: transcribe a sample audio feature vector."""
from src.pipeline import transcribe
from src.models import TEXT_CATEGORIES


def main():
    # Use a known class center for prediction
    sample = [0.0 + 0.3 * j for j in range(39)]
    sample[0] = 0.0  # class 0 = "hello world"
    result = transcribe(sample)
    print(f"Transcription: {result['transcription']}")
    print(f"Confidence: {result['confidence']}")
    print(f"Top 3: {result['top_3']}")
    print("\nDEMO OK")


if __name__ == "__main__":
    main()
