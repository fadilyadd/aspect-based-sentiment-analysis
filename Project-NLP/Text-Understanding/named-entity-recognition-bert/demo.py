"""Demo: NER on sample sentences."""
from pathlib import Path
from src.pipeline import run_pipeline, predict_texts


def main():
    model_path = Path(__file__).parent / "models" / "ner_rf.pkl"
    if not model_path.exists():
        print("Training first run...")
        run_pipeline()
    samples = [
        "John works at Google in Jakarta.",
        "Alice and Bob visited Tokyo to discuss AI.",
        "Microsoft announced that Mary will lead the COVID project in London.",
    ]
    results = predict_texts(samples)
    for r in results:
        print(f"> {r['text']}")
        for e in r["entities"]:
            print(f"  [{e['label']}] {e['text']} (conf={e['confidence']})")
    print("\\nDEMO OK")


if __name__ == "__main__":
    main()