"""
src/trainer.py — Enhanced training loop dengan logging dan checkpointing.
Mendukung: per-epoch metrics, per-class metrics, confusion matrix, LR scheduling.
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from tqdm import tqdm


class Trainer:
    """
    Training loop abstraction dengan:
      - Per-epoch loss/accuracy tracking
      - Learning rate scheduling
      - Model checkpointing (best + per-epoch)
      - Confusion matrix generation
      - Per-class precision/recall/F1
      - Training history JSON export
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
        device: torch.device,
        checkpoint_dir: Path,
        log_dir: Path,
        experiment_name: str = "experiment",
        class_names: Optional[List[str]] = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.log_dir = Path(log_dir)
        self.experiment_name = experiment_name
        self.class_names = class_names or [
            "airplane", "automobile", "bird", "cat", "deer",
            "dog", "frog", "horse", "ship", "truck"
        ]

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Training history
        self.history: Dict[str, List[float]] = {
            "train_loss": [], "train_acc": [], "train_top5_acc": [],
            "val_loss": [], "val_acc": [], "val_top5_acc": [],
            "lr": [],
        }

        # Per-class tracking (filled after validation)
        self.last_class_report: Optional[Dict] = None
        self.last_confusion_matrix: Optional[np.ndarray] = None

    # ─── Core step methods ────────────────────────────────────────────────────

    def _forward_pass(self, images: torch.Tensor, labels: torch.Tensor
                      ) -> tuple[float, float, float]:
        """Forward + backward + optimizer step. Returns (loss, acc, top5_acc)."""
        images = images.to(self.device)
        labels = labels.to(self.device)

        self.optimizer.zero_grad()
        outputs = self.model(images)
        loss = self.criterion(outputs, labels)

        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()

        # Metrics
        preds = outputs.argmax(dim=1)
        acc = (preds == labels).float().mean().item()

        # Top-5 accuracy
        top5 = outputs.topk(min(5, outputs.size(1)), dim=1)[1]
        top5_acc = (top5 == labels.unsqueeze(1)).any(dim=1).float().mean().item()

        return loss.item(), acc, top5_acc

    @torch.no_grad()
    def _eval_pass(self, images: torch.Tensor, labels: torch.Tensor
                   ) -> tuple[float, float, float]:
        """Forward-only pass untuk validation. Returns (loss, acc, top5_acc)."""
        images = images.to(self.device)
        labels = labels.to(self.device)

        outputs = self.model(images)
        loss = self.criterion(outputs, labels).item()

        preds = outputs.argmax(dim=1)
        acc = (preds == labels).float().mean().item()

        top5 = outputs.topk(min(5, outputs.size(1)), dim=1)[1]
        top5_acc = (top5 == labels.unsqueeze(1)).any(dim=1).float().mean().item()

        return loss, acc, top5_acc

    # ─── Epoch methods ────────────────────────────────────────────────────────

    def train_epoch(self, epoch: int) -> tuple[float, float]:
        """Latih satu epoch penuh."""
        self.model.train()
        total_loss, total_acc, total_top5 = 0.0, 0.0, 0.0
        n_batches = len(self.train_loader)

        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch+1} [Train]",
            leave=False,
            ncols=80,
        )
        for images, labels in pbar:
            loss, acc, top5 = self._forward_pass(images, labels)
            total_loss += loss
            total_acc += acc
            total_top5 += top5
            pbar.set_postfix(loss=f"{loss:.4f}", acc=f"{acc:.4f}")

        avg_loss = total_loss / n_batches
        avg_acc = total_acc / n_batches
        avg_top5 = total_top5 / n_batches

        self.history["train_loss"].append(avg_loss)
        self.history["train_acc"].append(avg_acc)
        self.history["train_top5_acc"].append(avg_top5)
        if self.scheduler:
            self.history["lr"].append(self.scheduler.get_last_lr()[0])

        return avg_loss, avg_acc

    def validate(self, epoch: int) -> tuple[float, float]:
        """Validasi satu epoch penuh — juga men-track semua predictions."""
        self.model.eval()

        all_preds: List[int] = []
        all_labels: List[int] = []
        total_loss, total_acc, total_top5 = 0.0, 0.0, 0.0
        n_batches = len(self.val_loader)

        pbar = tqdm(
            self.val_loader,
            desc=f"Epoch {epoch+1} [Val]",
            leave=False,
            ncols=80,
        )
        with torch.no_grad():
            for images, labels in pbar:
                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(images)
                loss = self.criterion(outputs, labels).item()

                preds = outputs.argmax(dim=1)
                acc = (preds == labels).float().mean().item()

                top5 = outputs.topk(min(5, outputs.size(1)), dim=1)[1]
                top5_acc = (top5 == labels.unsqueeze(1)).any(dim=1).float().mean().item()

                total_loss += loss
                total_acc += acc
                total_top5 += top5_acc

                all_preds.extend(preds.cpu().tolist())
                all_labels.extend(labels.cpu().tolist())

        avg_loss = total_loss / n_batches
        avg_acc = total_acc / n_batches
        avg_top5 = total_top5 / n_batches

        self.history["val_loss"].append(avg_loss)
        self.history["val_acc"].append(avg_acc)
        self.history["val_top5_acc"].append(avg_top5)

        # Compute confusion matrix & per-class metrics
        self.last_confusion_matrix = confusion_matrix(all_labels, all_preds)
        self.last_class_report = classification_report(
            all_labels, all_preds,
            target_names=self.class_names,
            output_dict=True,
            zero_division=0,
        )

        return avg_loss, avg_acc

    @torch.no_grad()
    def evaluate(self, data_loader: DataLoader) -> float:
        """Evaluasi akurasi pada dataloader tertentu (test set)."""
        self.model.eval()
        total_correct = 0
        total_samples = 0

        for images, labels in tqdm(data_loader, desc="Evaluating", leave=False):
            images = images.to(self.device)
            labels = labels.to(self.device)
            outputs = self.model(images)
            preds = outputs.argmax(dim=1)
            total_correct += (preds == labels).sum().item()
            total_samples += labels.size(0)

        accuracy = total_correct / total_samples
        return accuracy

    @torch.no_grad()
    def evaluate_full(self, data_loader: DataLoader
                      ) -> tuple[float, Dict, np.ndarray]:
        """
        Evaluasi lengkap: accuracy + classification_report + confusion_matrix.
        Returns: (accuracy, class_report_dict, confusion_matrix)
        """
        self.model.eval()
        all_preds: List[int] = []
        all_labels: List[int] = []
        total_correct = 0
        total_samples = 0

        for images, labels in tqdm(data_loader, desc="Full Evaluation", leave=False):
            images = images.to(self.device)
            labels = labels.to(self.device)
            outputs = self.model(images)
            preds = outputs.argmax(dim=1)
            total_correct += (preds == labels).sum().item()
            total_samples += labels.size(0)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

        accuracy = total_correct / total_samples
        cm = confusion_matrix(all_labels, all_preds)
        report = classification_report(
            all_labels, all_preds,
            target_names=self.class_names,
            output_dict=True,
            zero_division=0,
        )
        return accuracy, report, cm

    # ─── Save methods ─────────────────────────────────────────────────────────

    def save_history(self, plot_dir: Path) -> None:
        """Simpan plot training history + per-class metrics."""
        plot_dir = Path(plot_dir)
        plot_dir.mkdir(parents=True, exist_ok=True)

        # ── 1. Save JSON history ───────────────────────────────────────────
        history_path = plot_dir / "history.json"
        # Convert non-serializable entries
        clean_history = {k: [float(v) for v in vals] for k, vals in self.history.items()}
        with open(history_path, "w") as f:
            json.dump(clean_history, f, indent=2)

        # ── 2. Loss & Accuracy plots ────────────────────────────────────────
        epochs = range(1, len(self.history["train_loss"]) + 1)

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # Loss
        axes[0].plot(epochs, self.history["train_loss"], "b-", label="Train Loss", lw=2)
        axes[0].plot(epochs, self.history["val_loss"], "r-", label="Val Loss", lw=2)
        axes[0].set_xlabel("Epoch", fontsize=11)
        axes[0].set_ylabel("Loss", fontsize=11)
        axes[0].set_title("Loss per Epoch", fontsize=13, fontweight="bold")
        axes[0].legend(fontsize=10)
        axes[0].grid(True, alpha=0.3)

        # Accuracy
        axes[1].plot(epochs, self.history["train_acc"], "b-", label="Train Acc", lw=2)
        axes[1].plot(epochs, self.history["val_acc"], "r-", label="Val Acc", lw=2)
        axes[1].set_xlabel("Epoch", fontsize=11)
        axes[1].set_ylabel("Accuracy", fontsize=11)
        axes[1].set_title("Accuracy per Epoch", fontsize=13, fontweight="bold")
        axes[1].legend(fontsize=10)
        axes[1].grid(True, alpha=0.3)

        # Learning Rate
        if self.history["lr"]:
            axes[2].plot(epochs, self.history["lr"], "g-", lw=2)
            axes[2].set_xlabel("Epoch", fontsize=11)
            axes[2].set_ylabel("Learning Rate", fontsize=11)
            axes[2].set_title("Learning Rate Schedule", fontsize=13, fontweight="bold")
            axes[2].set_yscale("log")
            axes[2].grid(True, alpha=0.3)

        plt.suptitle(
            f"Training History — {self.experiment_name}",
            fontsize=15, fontweight="bold", y=1.02
        )
        plt.tight_layout()
        plt.savefig(plot_dir / "training_history.png", dpi=150, bbox_inches="tight")
        plt.close()

        # ── 3. Confusion Matrix ──────────────────────────────────────────────
        if self.last_confusion_matrix is not None:
            self._plot_confusion_matrix(plot_dir)

        # ── 4. Per-class metrics bar chart ───────────────────────────────────
        if self.last_class_report is not None:
            self._plot_class_metrics(plot_dir)

        print(f"[INFO] History & plots saved to: {plot_dir}")

    def _plot_confusion_matrix(self, plot_dir: Path) -> None:
        """Plot confusion matrix heatmap."""
        cm = self.last_confusion_matrix
        # Normalize per row (per class recall)
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        cm_norm = np.nan_to_num(cm_norm)

        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            cm_norm,
            annot=False,        # annotation ditambahkan manual per cell
            fmt=".2f",
            cmap="Blues",
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            ax=ax,
            vmin=0, vmax=1,
            cbar_kws={"label": "Recall (Row Normalized)"},
        )
        # Tambah teks count di setiap cell
        for i in range(len(self.class_names)):
            for j in range(len(self.class_names)):
                color = "white" if cm_norm[i, j] > 0.5 else "black"
                ax.text(
                    j + 0.5, i + 0.5,
                    f"{cm_norm[i, j]:.2f}\n({cm[i, j]})",
                    ha="center", va="center",
                    fontsize=7, color=color
                )
        ax.set_xlabel("Predicted Label", fontsize=11)
        ax.set_ylabel("True Label", fontsize=11)
        ax.set_title(
            f"Confusion Matrix — {self.experiment_name}",
            fontsize=13, fontweight="bold"
        )
        plt.tight_layout()
        plt.savefig(plot_dir / "confusion_matrix.png", dpi=150, bbox_inches="tight")
        plt.close()

        # Save raw confusion matrix
        np.save(plot_dir / "confusion_matrix.npy", cm)

    def _plot_class_metrics(self, plot_dir: Path) -> None:
        """Plot precision/recall/F1 per class sebagai grouped bar chart."""
        report = self.last_class_report

        classes = self.class_names
        precision = [report[c]["precision"] for c in classes]
        recall    = [report[c]["recall"] for c in classes]
        f1        = [report[c]["f1-score"] for c in classes]

        x = np.arange(len(classes))
        width = 0.25

        fig, ax = plt.subplots(figsize=(14, 6))
        ax.bar(x - width, precision, width, label="Precision", color="#3498db")
        ax.bar(x,        recall,    width, label="Recall",    color="#e74c3c")
        ax.bar(x + width, f1,       width, label="F1-Score",  color="#2ecc71")

        ax.set_xlabel("Class", fontsize=11)
        ax.set_ylabel("Score", fontsize=11)
        ax.set_title(
            f"Per-Class Metrics — {self.experiment_name}",
            fontsize=13, fontweight="bold"
        )
        ax.set_xticks(x)
        ax.set_xticklabels(classes, rotation=45, ha="right")
        ax.set_ylim(0, 1.1)
        ax.legend(fontsize=10)
        ax.grid(True, axis="y", alpha=0.3)

        # Macro avg line
        macro_p = report["macro avg"]["precision"]
        macro_r = report["macro avg"]["recall"]
        macro_f = report["macro avg"]["f1-score"]
        ax.axhline(macro_f, color="green", linestyle="--", alpha=0.5, lw=1.5)
        ax.text(len(classes) - 0.5, macro_f + 0.02, f"Macro F1={macro_f:.3f}",
                fontsize=9, color="green")

        plt.tight_layout()
        plt.savefig(plot_dir / "per_class_metrics.png", dpi=150, bbox_inches="tight")
        plt.close()

        # Save classification report JSON
        report_path = plot_dir / "classification_report.json"
        # Convert numpy types to native
        def convert(obj):
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.integer):
                return int(obj)
            return obj
        serializable = {k: {kk: convert(vv) for kk, vv in v.items()}
                            for k, v in report.items()}
        with open(report_path, "w") as f:
            json.dump(serializable, f, indent=2)
