"""
demo.py — Sentiment Analysis Dashboard
Port: 5013
Uses src/inference.predict_sentiment with distilbert-base-multilingual-cased.
Run: python demo.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from inference import predict_sentiment, load_model

def main():
    model, tokenizer = load_model()
    model.eval()

    texts = [
        "Produk ini sangat bagus dan memuaskan!",
        "Pelayanan很差，tidak recomended.",
        "Lumayanlah ya, biasa aja sih.",
    ]
    for text in texts:
        label, conf = predict_sentiment(text, model, tokenizer)
        print(f"[{label.upper():8s}] {conf:.2%}  {text}")

if __name__ == "__main__":
    main()
