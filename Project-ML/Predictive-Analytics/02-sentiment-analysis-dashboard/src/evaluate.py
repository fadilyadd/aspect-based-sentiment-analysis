"""
Evaluation Pipeline — Model metrics, classification report, confusion matrix
Author: Fadil Iyad Rofid
"""

from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader

from .inference import predict_sentiment
from .train import SentimentDataset


def evaluate_model(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    labels: list[int],
    label_names: list[str] | None = None,
    batch_size: int = 32,
) -> dict[str, Any]:
    """
    Evaluate a fine-tuned sentiment model on a test set.

    Args:
        model: Trained model
        tokenizer: Corresponding tokenizer
        texts: List of raw input texts
        labels: List of integer labels
        label_names: Optional list of class names
        batch_size: Batch size for inference

    Returns:
        Dictionary with all metrics
    """
    if label_names is None:
        label_names = ["negative", "neutral", "positive"]

    device = next(model.parameters()).device
    model.eval()

    preds, confs = [], []
    dataset = SentimentDataset(texts, labels, tokenizer)
    loader = DataLoader(dataset, batch_size=batch_size)

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            batch_preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()
            batch_probs = torch.softmax(outputs.logits, dim=-1).max(dim=1).values.cpu().numpy()
            preds.extend(batch_preds)
            confs.extend(batch_probs)

    preds = np.array(preds)
    labels_arr = np.array(labels)

    # Metrics
    metrics = {
        "accuracy": float((preds == labels_arr).mean()),
        "precision_macro": float(precision_score(labels_arr, preds, average="macro")),
        "recall_macro": float(recall_score(labels_arr, preds, average="macro")),
        "f1_macro": float(f1_score(labels_arr, preds, average="macro")),
        "precision_weighted": float(precision_score(labels_arr, preds, average="weighted")),
        "recall_weighted": float(recall_score(labels_arr, preds, average="weighted")),
        "f1_weighted": float(f1_score(labels_arr, preds, average="weighted")),
        "confusion_matrix": confusion_matrix(labels_arr, preds).tolist(),
    }

    # Per-class metrics
    report = classification_report(
        labels_arr,
        preds,
        target_names=label_names,
        output_dict=True,
    )
    metrics["classification_report"] = report

    return metrics


def print_evaluation_report(metrics: dict[str, Any]) -> None:
    """Pretty-print the evaluation report."""
    print("=" * 55)
    print("         EVALUASI MODEL ANALISIS SENTIMEN")
    print("=" * 55)
    print(f"  Accuracy         : {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.1f}%)")
    print(f"  Precision (macro): {metrics['precision_macro']:.4f}")
    print(f"  Recall (macro)   : {metrics['recall_macro']:.4f}")
    print(f"  F1-Score (macro) : {metrics['f1_macro']:.4f}")
    print("-" * 55)
    print("  Per-Class Metrics:")
    for cls, data in metrics["classification_report"].items():
        if isinstance(data, dict) and "f1-score" in data:
            print(
                f"    {cls:12s} | P: {data['precision']:.3f} "
                f"| R: {data['recall']:.3f} | F1: {data['f1-score']:.3f} "
                f"| Support: {int(data['support'])}"
            )
    print("=" * 55)
    print("  Confusion Matrix:")
    cm = metrics["confusion_matrix"]
    print("                 Prediksi")
    print("            Neg    Neu    Pos")
    for i, row in enumerate(cm):
        label = ["Neg", "Neu", "Pos"][i]
        print(f"  Aktual {label}  {row[0]:4d}  {row[1]:4d}  {row[2]:4d}")
    print("=" * 55)
