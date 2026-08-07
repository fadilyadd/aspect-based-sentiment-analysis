"""
Inference Pipeline — Load model & predict sentiment
Author: Fadil Iyad Rofid
"""

from typing import Tuple

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "distilbert-base-multilingual-cased"
LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}


@torch.no_grad()
def predict_sentiment(
    text: str,
    model: AutoModelForSequenceClassification,
    tokenizer: AutoTokenizer,
    max_length: int = 128,
) -> Tuple[str, float]:
    """
    Predict sentiment for a single text input.

    Args:
        text: Raw input text (Indonesian)
        model: Fine-tuned sequence classification model
        tokenizer: Corresponding tokenizer

    Returns:
        Tuple of (sentiment_label, confidence_score)
    """
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        padding=True,
    )

    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    outputs = model(**inputs)
    probs = torch.softmax(outputs.logits, dim=-1)
    confidence, predicted_class = torch.max(probs, dim=-1)

    label = LABEL_MAP.get(predicted_class.item(), "neutral")
    conf = confidence.item()

    return label, conf


def load_model(
    model_path: str = "models/saved_model",
    model_name: str = MODEL_NAME,
) -> Tuple[AutoModelForSequenceClassification, AutoTokenizer]:
    """
    Load fine-tuned model and tokenizer from disk.

    Args:
        model_path: Path to saved model directory
        model_name: HuggingFace model name (fallback)

    Returns:
        Tuple of (model, tokenizer)
    """
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSequenceClassification.from_pretrained(model_path)
        model.eval()
        return model, tokenizer
    except Exception:
        # Fallback: load pretrained model without fine-tuned weights
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=3,
        )
        model.eval()
        return model, tokenizer


def batch_predict(
    texts: list[str],
    model: AutoModelForSequenceClassification,
    tokenizer: AutoTokenizer,
) -> list[Tuple[str, float]]:
    """
    Run inference on a batch of texts.

    Args:
        texts: List of input strings
        model: Fine-tuned model
        tokenizer: Corresponding tokenizer

    Returns:
        List of (label, confidence) tuples
    """
    results = []
    for text in texts:
        label, conf = predict_sentiment(text, model, tokenizer)
        results.append((label, conf))
    return results
