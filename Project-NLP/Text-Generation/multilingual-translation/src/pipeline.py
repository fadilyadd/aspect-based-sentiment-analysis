"""Pipeline: train + translate for EN->ID."""
from src.loader import load_data
from src.models import train as train_model, translate, score, load as load_model


def run_pipeline():
    pairs = load_data()
    print(f"Loaded {len(pairs)} EN-ID pairs, dictionary size={len(__import__('src').loader.EN_ID)}")
    dictionary = train_model()
    print(f"Trained dictionary ({len(dictionary)} entries)")
    for i, (en, id_) in enumerate(pairs[:5]):
        pred = translate(dictionary, en)
        s = score(dictionary, en, id_)
        print(f"  EN: {en}\n  ID: {pred}\n  ref: {id_}\n  score: {s}\n")
    avg = sum(score(dictionary, en, id_) for en, id_ in pairs) / len(pairs)
    print(f"Average token overlap on full corpus: {avg:.3f}")
    return avg


def predict(texts: list[str]):
    dictionary = load_model()
    return [{"translation": translate(dictionary, t), "text_preview": t[:80]} for t in texts]


if __name__ == "__main__":
    run_pipeline()