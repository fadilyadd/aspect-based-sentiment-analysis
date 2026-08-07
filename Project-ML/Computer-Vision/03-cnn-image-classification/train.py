#!/usr/bin/env python3
"""
train.py — Entry point untuk melatih model klasifikasi CIFAR-10.

Mendukung:
  - ResNet50 pretrained (transfer learning)
  - EfficientNet-B0 pretrained (transfer learning)
  - ResNet20 from scratch (baseline comparison)
  - Experiment tracking via CSV + optional W&B

Contoh penggunaan:
    python train.py --model resnet50 --epochs 30 --batch-size 128
    python train.py --model efficientnet_b0 --epochs 30
    python train.py --model resnet20_scratch --epochs 50
    python train.py --model all --epochs 10  # bandingkan semua model
"""

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

# Project modules
from data.dataset import get_cifar10_loaders, get_cifar10_sample_images
from models.resnet import ResNet50CIFAR, resnet20_cifar
from models.efficientnet import EfficientNetCIFAR
from src.augmentation import get_train_transforms, get_test_transforms
from src.trainer import Trainer
from src.utils import (
    CIFAR10_CLASSES, logger, set_seed, save_checkpoint, load_checkpoint
)


# ─────────────────────────────────────────────────────────────────────────────
#  Model factory
# ─────────────────────────────────────────────────────────────────────────────
def build_model(model_name: str, num_classes: int = 10, pretrained: bool = True):
    """Factory untuk membuat model berdasarkan nama."""
    if model_name == "resnet50":
        return ResNet50CIFAR(num_classes=num_classes, pretrained=pretrained)
    elif model_name == "efficientnet_b0":
        return EfficientNetCIFAR(num_classes=num_classes, pretrained=pretrained)
    elif model_name == "resnet20_scratch":
        return resnet20_cifar(num_classes=num_classes)
    else:
        raise ValueError(f"Model tidak dikenal: {model_name}")


# ─────────────────────────────────────────────────────────────────────────────
#  CSV experiment logger
# ─────────────────────────────────────────────────────────────────────────────
class ExperimentLogger:
    """Log metrik training ke CSV untuk tracking eksperimen."""

    def __init__(self, log_path: Path):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = [
            "timestamp", "model", "epoch", "phase",
            "train_loss", "train_acc",
            "val_loss", "val_acc",
            "lr", "elapsed_s"
        ]
        self._init_file()

    def _init_file(self):
        if not self.log_path.exists():
            with open(self.log_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self.fieldnames)
                writer.writeheader()

    def log(self, model: str, epoch: int, phase: str,
            train_loss: float, train_acc: float,
            val_loss: float, val_acc: float,
            lr: float, elapsed: float):
        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "model": model,
            "epoch": epoch,
            "phase": phase,
            "train_loss": f"{train_loss:.6f}",
            "train_acc": f"{train_acc:.6f}",
            "val_loss": f"{val_loss:.6f}",
            "val_acc": f"{val_acc:.6f}",
            "lr": f"{lr:.8f}",
            "elapsed_s": f"{elapsed:.1f}",
        }
        with open(self.log_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(row)


# ─────────────────────────────────────────────────────────────────────────────
#  Training 1 model
# ─────────────────────────────────────────────────────────────────────────────
def train_one_model(
    model_name: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    num_workers: int,
    data_dir: str,
    output_dir: Path,
    seed: int,
    device: torch.device,
    experiment_logger: ExperimentLogger,
    pretrained: bool = True,
) -> dict:
    """Latih satu model, return dict hasil."""

    set_seed(seed)
    logger.info(f"\n{'═' * 60}")
    logger.info(f"  MODEL: {model_name.upper()} | Pretrained: {pretrained}")
    logger.info(f"  Epochs: {epochs} | Batch: {batch_size} | LR: {lr}")
    logger.info(f"{'═' * 60}")

    # ── Dataset ──────────────────────────────────────────────────────────────
    train_loader, val_loader, test_loader, class_names = get_cifar10_loaders(
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        val_ratio=0.1,
        seed=seed,
    )

    # ── Model ────────────────────────────────────────────────────────────────
    model = build_model(model_name, num_classes=10, pretrained=pretrained)
    model = model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"  Total params : {total_params:,}")
    logger.info(f"  Trainable    : {trainable:,}")

    # ── Optimizer & Scheduler ────────────────────────────────────────────────
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    # ── Trainer ─────────────────────────────────────────────────────────────
    checkpoint_dir = output_dir / "checkpoints" / model_name
    log_dir = output_dir / "logs"
    plot_dir = output_dir / "plots" / model_name

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        checkpoint_dir=checkpoint_dir,
        log_dir=log_dir,
        experiment_name=model_name,
    )

    # ── Training Loop ────────────────────────────────────────────────────────
    best_val_acc = 0.0
    best_epoch = 0
    phase = "frozen"
    phase_map = {0: "frozen", 5: "partial", 15: "full"}

    print(f"\n  Train: {len(train_loader.dataset):,} | Val: {len(val_loader.dataset):,}")
    print("-" * 72)
    print(
        f"  {'Epoch':>5} | {'TrnLoss':>8} | {'TrnAcc':>7} | "
        f"{'ValLoss':>8} | {'ValAcc':>7} | {'LR':>10} | {'Time':>6}s"
    )
    print("-" * 72)

    for epoch in range(epochs):
        epoch_start = time.time()

        # ── Fine-tuning phase scheduling ────────────────────────────────────
        if model_name in ("resnet50", "efficientnet_b0"):
            if epoch == 5:
                logger.info("  → [Phase 2] Unfreezing last layers...")
                model.unfreeze_layers(unfreeze_ratio=0.5)
                for pg in optimizer.param_groups:
                    pg["lr"] = 5e-4
                phase = "partial"
            elif epoch == 15:
                logger.info("  → [Phase 3] Full unfreeze...")
                model.unfreeze_all()
                for pg in optimizer.param_groups:
                    pg["lr"] = 1e-5

        # ── Train & Validate ───────────────────────────────────────────────
        train_loss, train_acc = trainer.train_epoch(epoch)
        val_loss, val_acc = trainer.validate(epoch)
        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - epoch_start

        # ── Print progress ─────────────────────────────────────────────────
        print(
            f"  {epoch+1:>5}/{epochs} | "
            f"{train_loss:>8.4f} | {train_acc:>7.4f} | "
            f"{val_loss:>8.4f} | {val_acc:>7.4f} | "
            f"{current_lr:>10.6f} | {elapsed:>5.1f}s"
        )

        # ── Log to CSV ─────────────────────────────────────────────────────
        experiment_logger.log(
            model=model_name,
            epoch=epoch + 1,
            phase=phase,
            train_loss=train_loss,
            train_acc=train_acc,
            val_loss=val_loss,
            val_acc=val_acc,
            lr=current_lr,
            elapsed=elapsed,
        )

        # ── Checkpoint ─────────────────────────────────────────────────────
        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc
            best_epoch = epoch + 1
        save_checkpoint(
            model, optimizer, scheduler, epoch,
            val_acc, is_best, checkpoint_dir, filename=model_name
        )

    print("-" * 72)

    # ── Final test evaluation ───────────────────────────────────────────────
    logger.info("\n  Running final test evaluation...")
    test_acc = trainer.evaluate(test_loader)

    logger.info(f"\n  ★ Best Val Acc : {best_val_acc:.4f} (epoch {best_epoch})")
    logger.info(f"  ★ Test Accuracy: {test_acc:.4f}")

    # ── Save history plots ───────────────────────────────────────────────────
    trainer.save_history(plot_dir)

    # ── Collect results ─────────────────────────────────────────────────────
    results = {
        "model": model_name,
        "pretrained": pretrained,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "best_val_acc": best_val_acc,
        "best_epoch": best_epoch,
        "test_acc": test_acc,
        "total_params": total_params,
        "trainable_params": trainable,
    }
    return results


# ─────────────────────────────────────────────────────────────────────────────
#  Argument parser
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="Train CIFAR-10 CNN Classifier dengan Transfer Learning"
    )
    parser.add_argument(
        "--model", type=str, default="resnet50",
        choices=["resnet50", "efficientnet_b0", "resnet20_scratch", "all"],
        help="Model arsitektur"
    )
    parser.add_argument("--epochs", type=int, default=30, help="Jumlah epoch")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate awal")
    parser.add_argument(
        "--weight-decay", type=float, default=1e-4, help="Weight decay"
    )
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--data-dir", type=str, default="./data", help="Dataset directory")
    parser.add_argument("--output-dir", type=str, default="./outputs", help="Output directory")
    parser.add_argument("--resume", type=str, default=None, help="Path checkpoint untuk resume")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--device", type=str, default="cuda", help="Device (cuda/cpu)"
    )
    parser.add_argument(
        "--no-pretrained", action="store_true",
        help="Tidak gunakan pretrained weights (untuk resnet50/efficientnet_b0)"
    )
    parser.add_argument(
        "--experiment-tag", type=str, default="",
        help="Tag tambahan untuk experiment log"
    )
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    set_seed(args.seed)

    # ── Device ──────────────────────────────────────────────────────────────
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"\n[INFO] Device  : {device}")
    if device.type == "cuda":
        print(f"[INFO] GPU      : {torch.cuda.get_device_name(0)}")
    print(f"[INFO] Seed     : {args.seed}")

    # ── Output dirs ─────────────────────────────────────────────────────────
    output_dir = Path(args.output_dir)
    log_path = output_dir / "logs" / "experiments.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    experiment_logger = ExperimentLogger(log_path)

    # ── Show sample images ──────────────────────────────────────────────────
    try:
        samples = get_cifar10_sample_images(args.data_dir, num_samples=16)
        logger.info(f"\n  Sample images loaded: {samples.shape}")
        # Save sample grid
        import matplotlib.pyplot as plt
        import torchvision.utils as vutils
        sample_dir = output_dir / "plots"
        sample_dir.mkdir(parents=True, exist_ok=True)
        grid = vutils.make_grid(samples, nrow=4, padding=2, pad_value=1)
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(grid.permute(1, 2, 0))
        ax.axis("off")
        ax.set_title("Sample CIFAR-10 Images", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(sample_dir / "sample_images.png", dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"  Sample images saved ke: {sample_dir / 'sample_images.png'}")
    except Exception as e:
        logger.warning(f"  Gagal generate sample images: {e}")

    # ── Model list ──────────────────────────────────────────────────────────
    if args.model == "all":
        models_to_train = [
            {"name": "resnet50", "pretrained": not args.no_pretrained},
            {"name": "efficientnet_b0", "pretrained": not args.no_pretrained},
            {"name": "resnet20_scratch", "pretrained": False},
        ]
    elif args.model == "resnet20_scratch":
        models_to_train = [{"name": "resnet20_scratch", "pretrained": False}]
    else:
        models_to_train = [{"name": args.model, "pretrained": not args.no_pretrained}]

    # ── Train each model ─────────────────────────────────────────────────────
    all_results = []
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for cfg in models_to_train:
        model_name = cfg["name"]
        pretrained = cfg["pretrained"]

        # Reset seed per model untuk fair comparison
        set_seed(args.seed)

        result = train_one_model(
            model_name=model_name,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            num_workers=args.num_workers,
            data_dir=args.data_dir,
            output_dir=output_dir,
            seed=args.seed,
            device=device,
            experiment_logger=experiment_logger,
            pretrained=pretrained,
        )
        all_results.append(result)

    # ── Comparison summary ───────────────────────────────────────────────────
    if len(all_results) > 1:
        print("\n")
        logger.info("╔══════════════════════════════════════════════════════════════╗")
        logger.info("║           EXPERIMENT COMPARISON SUMMARY                       ║")
        logger.info("╠══════════════════════════════════════════════════════════════╣")
        logger.info(
            f"  {'Model':<20} | {'Params':>10} | {'Val Acc':>8} | {'Test Acc':>8}"
        )
        logger.info("╠" + "─" * 20 + "┼" + "─" * 12 + "┼" + "─" * 10 + "┼" + "─" * 10)
        for r in all_results:
            logger.info(
                f"  {r['model']:<20} | {r['total_params']:>10,} | "
                f"{r['best_val_acc']:>8.4f} | {r['test_acc']:>8.4f}"
            )
        logger.info("╚══════════════════════════════════════════════════════════════╝")

        # Save comparison results
        comp_path = output_dir / "logs" / f"comparison_{timestamp}.json"
        with open(comp_path, "w") as f:
            json.dump(all_results, f, indent=2)
        logger.info(f"\n  Comparison results: {comp_path}")

    elif len(all_results) == 1:
        r = all_results[0]
        print("\n")
        logger.info("╔══════════════════════════════════════════════════════════════╗")
        logger.info("║                    TRAINING RESULT                            ║")
        logger.info("╠══════════════════════════════════════════════════════════════╣")
        logger.info(f"  Model           : {r['model']}")
        logger.info(f"  Pretrained      : {r['pretrained']}")
        logger.info(f"  Epochs trained  : {r['epochs']}")
        logger.info(f"  Best Val Acc    : {r['best_val_acc']:.4f}  (epoch {r['best_epoch']})")
        logger.info(f"  Final Test Acc  : {r['test_acc']:.4f}")
        logger.info(f"  Total Params    : {r['total_params']:,}")
        logger.info("╚══════════════════════════════════════════════════════════════╝")

    logger.info(f"\n  Experiment log  : {log_path}")
    logger.info(f"  Outputs         : {output_dir}")
    logger.info("\n✓ Training selesai!")


if __name__ == "__main__":
    main()
