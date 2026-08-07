"""
models/efficientnet.py — EfficientNet-B0 adapted for CIFAR-10.

EfficientNet-B0 menggunakan compound scaling (depth, width, resolution).
Default input: 224x224. Untuk CIFAR-10 (32x32), kita interpolasi fitur
dan replace classifier head untuk 10 kelas.
"""

import torch
import torch.nn as nn
import torchvision.models as models


class EfficientNetCIFAR(nn.Module):
    """
    EfficientNet-B0 untuk klasifikasi CIFAR-10.

    Menggunakan pretrained weights dari ImageNet dan diadaptasi:
      - Replace classifier head: 1280 → num_classes
      - Input interpolation tetap karena AdaptiveAvgPool2d adaptif
      - Tambahan dropout untuk regularisasi
    """

    def __init__(self, num_classes: int = 10, pretrained: bool = True):
        super().__init__()
        self.num_classes = num_classes

        # Load pretrained EfficientNet-B0
        if pretrained:
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        else:
            weights = None

        self.backbone = models.efficientnet_b0(weights=weights)

        # Replace classifier head
        in_features = self.backbone.classifier[1].in_features  # 1280
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.4, inplace=True),
            nn.Linear(in_features, num_classes)
        )

    def unfreeze_layers(self, unfreeze_ratio: float = 1.0):
        """
        Fine-tuning bertahap untuk EfficientNet.
        Default: unfreeze semua dari classifier ke atas.
        unfreeze_ratio=1.0: full unfreeze.
        """
        if unfreeze_ratio >= 1.0:
            for param in self.backbone.parameters():
                param.requires_grad = True
            return

        # Freeze backbone
        for param in self.backbone.features.parameters():
            param.requires_grad = False

        # Unfreeze classifier + beberapa blocks terakhir
        for param in self.backbone.avgpool.parameters():
            param.requires_grad = True
        for param in self.backbone.classifier.parameters():
            param.requires_grad = True

        # Unfreeze last few feature blocks
        features = self.backbone.features
        for i in range(max(0, len(features) - 3), len(features)):
            for param in features[i].parameters():
                param.requires_grad = True

    def unfreeze_all(self):
        for param in self.backbone.parameters():
            param.requires_grad = True

    def freeze_all(self):
        for param in self.backbone.parameters():
            param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
