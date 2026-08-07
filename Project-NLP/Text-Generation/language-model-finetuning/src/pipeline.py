"""Pipeline: train + evaluate for language model fine-tuning."""
from src.loader import generate_pairs
from src.models import train as train_model, evaluate_pair, load as load_model


def run_pipeline():
    prompts, completions, scores = generate_pairs(n=200)
    print(f"Loaded {len(prompts)} prompt-completion pairs")
    model = train_model()
    print(f"Trained n-gram model: vocab={model['vocab_size']}, bigrams={len(model['bigrams'])}, trigrams={len(model['trigrams'])}")
    for i in range(5):
        r = evaluate_pair(model, prompts[i], completions[i])
        print(f"  pair{i}: ppl={r['perplexity_score']} (target: {scores[i]})")
    mae = sum(
        abs(evaluate_pair(model, prompts[i], completions[i])["perplexity_score"] - scores[i])
        for i in range(len(prompts))
    ) / len(prompts)
    print(f"\nMean abs error vs generator: {mae:.3f}")
    return mae


def predict(pairs: list[dict]):
    model = load_model()
    return [evaluate_pair(model, p["prompt"], p["completion"]) for p in pairs]


if __name__ == "__main__":
    run_pipeline()