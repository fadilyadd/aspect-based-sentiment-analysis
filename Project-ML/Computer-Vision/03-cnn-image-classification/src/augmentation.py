"""
src/augmentation.py — Data augmentation pipelines.
"""

from torchvision import transforms


def get_train_transforms():
    """
    Augmentasi untuk data training CIFAR-10.
    Komposisi:
      - RandomCrop(32, padding=4): potong acak dengan padding
      - RandomHorizontalFlip(): flip horizontal acak
      - RandomRotation(15): rotasi hingga ±15°
      - ColorJitter: variasi kecerahan, kontras, saturasi
      - CutOut: menutupi region acak untuk regularisasi
      - Normalize: normalisasi statistik CIFAR-10
    """
    return transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.1
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.491, 0.482, 0.447],
            std=[0.247, 0.243, 0.261]
        ),
        # CutOut regularization
        transforms.RandomErasing(p=0.3, scale=(0.02, 0.15), ratio=(0.3, 3.3)),
    ])


def get_test_transforms():
    """
    Transformasi untuk data validation / test.
    Tanpa augmentasi — hanya resize, konversi, dan normalisasi.
    """
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.491, 0.482, 0.447],
            std=[0.247, 0.243, 0.261]
        ),
    ])


def get_inference_transforms(size: int = 32):
    """Transformasi untuk inferensi gambar baru."""
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.491, 0.482, 0.447],
            std=[0.247, 0.243, 0.261]
        ),
    ])
