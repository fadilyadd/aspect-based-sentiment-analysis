"""
src/utils.py — Helper utilities.
"""

import random
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.optim as optim

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# Setup basic logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)


def set_seed(seed: int = 42):
    """Set random seed untuk reproduktibilitas."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logger.info(f"Random seed set to: {seed}")


def get_device(device_str: str = "cuda") -> torch.device:
    """Return torch.device, fallback ke cpu jika cuda unavailable."""
    if device_str == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def save_checkpoint(model, optimizer, scheduler, epoch, val_acc,
                    is_best: bool, checkpoint_dir: Path, filename: str = "checkpoint"):
    """Simpan model checkpoint."""
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "val_acc": val_acc,
    }

    # Regular checkpoint every epoch
    ckpt_path = checkpoint_dir / f"{filename}_e{epoch+1:03d}.pt"
    torch.save(checkpoint, ckpt_path)

    # Best model (overwrite)
    if is_best:
        best_path = checkpoint_dir / "best_model.pt"
        torch.save(checkpoint, best_path)
        logger.info(f"  ★ New best model saved: {val_acc:.4f}")


def load_checkpoint(model, checkpoint_path: str, device: torch.device):
    """Load model checkpoint, return (start_epoch, best_val_acc)."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    start_epoch = checkpoint.get("epoch", 0) + 1
    best_val_acc = checkpoint.get("val_acc", 0.0)
    return start_epoch, best_val_acc


def load_model(checkpoint_path: str, model_type: str, num_classes: int, device: torch.device):
    """Load model architecture + weights from checkpoint."""
    if model_type == "resnet50":
        from models.resnet import ResNet50CIFAR
        model = ResNet50CIFAR(num_classes=num_classes)
    elif model_type == "efficientnet_b0":
        from models.efficientnet import EfficientNetCIFAR
        model = EfficientNetCIFAR(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    return model
