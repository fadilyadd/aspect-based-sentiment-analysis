#!/usr/bin/env python3
"""
eval.py — Evaluation script untuk klasifikasi CIFAR-10.

Usage:
    python eval.py --model outputs/checkpoints/best_model.pt
    python eval.py --model outputs/checkpoints/best_model.pt --output-dir outputs/plots
"""

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    top_k_accuracy_score,
)
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from models.resnet import ResNet50CIFAR
from models.efficientnet import EfficientNetCIFAR
from src.augmentation import get_test_transforms
from src.utils import load_model, get_device, CIFAR10_CLASSES


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate CIFAR-10 Classifier")
    parser.add_argument("--model", type=str, required=True,
                        help="Path ke file model checkpoint (.pt)")
    parser.add_argument("--model-type", type=str, default="resnet50",
                        choices=["resnet50", "efficientnet_b0", "resnet20_scratch"])
    parser.add_argument("--data-dir", type=str, default="./data",
                        help="Direktori dataset CIFAR-10")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--output-dir", type=str, default="./outputs/plots",
                        help="Direktori output plot")
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def plot_confusion_matrix(cm, class_names, save_path):
    """Plot dan simpan confusion matrix."""
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        ax=ax, linewidths=0.5, linecolor="gray"
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title("Confusion Matrix — CIFAR-10 Classification", fontsize=14, fontweight="bold")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Confusion matrix saved to: {save_path}")


def plot_per_class_accuracy(cm, class_names, save_path):
    """Plot akurasi per kelas."""
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    per_class_acc = np.nan_to_num(per_class_acc)  # Handle zero division

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = plt.cm.RdYlGn(per_class_acc)
    bars = ax.bar(class_names, per_class_acc, color=colors, edgecolor="black", linewidth=0.5)

    for bar, acc in zip(bars, per_class_acc):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{acc:.1%}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xlabel("Class", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Per-Class Accuracy — CIFAR-10", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 1.08)
    ax.axhline(y=np.mean(per_class_acc), color="red", linestyle="--",
               label=f"Mean: {np.mean(per_class_acc):.2%}")
    ax.legend()
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Per-class accuracy plot saved to: {save_path}")


def main():
    args = parse_args()

    device = get_device(args.device)
    print(f"[INFO] Using device: {device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ─── Load Model ───
    print(f"[INFO] Loading model: {args.model}")
    model = load_model(args.model, args.model_type, num_classes=10, device=device)
    model.eval()

    # ─── Load Test Dataset ───
    print("[INFO] Loading CIFAR-10 test dataset...")
    test_dataset = datasets.CIFAR10(
        root=args.data_dir, train=False, download=True,
        transform=get_test_transforms()
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers, pin_memory=True
    )
    print(f"[INFO] Test samples: {len(test_dataset)}")

    # ─── Inference ───
    print("[INFO] Running inference on test set...")
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)

            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # ─── Metrics ───
    print("\n" + "=" * 60)
    print("  HASIL EVALUASI MODEL")
    print("=" * 60)

    # Overall Accuracy
    overall_acc = accuracy_score(all_labels, all_preds)
    top5_acc = top_k_accuracy_score(all_labels, all_probs, k=5)
    print(f"\n  Overall Accuracy : {overall_acc:.4f} ({overall_acc:.2%})")
    print(f"  Top-5 Accuracy   : {top5_acc:.4f} ({top5_acc:.2%})")

    # Classification Report
    report = classification_report(
        all_labels, all_preds,
        target_names=CIFAR10_CLASSES,
        digits=4
    )
    print(f"\n  Classification Report:\n{report}")

    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)

    # Save plots
    plot_confusion_matrix(cm, CIFAR10_CLASSES, output_dir / "confusion_matrix.png")
    plot_per_class_accuracy(cm, CIFAR10_CLASSES, output_dir / "per_class_accuracy.png")

    # Save metrics to text file
    with open(output_dir / "metrics.txt", "w") as f:
        f.write(f"CIFAR-10 Evaluation Results\n")
        f.write(f"Model: {args.model}\n")
        f.write(f"Test Samples: {len(test_dataset)}\n\n")
        f.write(f"Overall Accuracy: {overall_acc:.4f}\n")
        f.write(f"Top-5 Accuracy: {top5_acc:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(report)
        f.write("\nConfusion Matrix:\n")
        f.write(str(cm))

    print(f"\n[INFO] All evaluation results saved to: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
