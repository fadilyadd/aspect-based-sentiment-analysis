"""
models/resnet.py — ResNet50 adapted for CIFAR-10 (32x32 input).

Modifikasi dari torchvision ResNet:
  - Input stem: 7x7 conv (stride=2) → 3x3 conv (stride=1)
  - MaxPool dihapus (terlalu banyak downsampling untuk 32x32)
  - AdaptiveAvgPool2d((1,1)) untuk output fitur tetap
  - Fully connected layer baru untuk 10 kelas CIFAR-10
"""

import torch
import torch.nn as nn
import torchvision.models as models


class ResNet50CIFAR(nn.Module):
    """
    ResNet50 untuk klasifikasi CIFAR-10.

    Arsitektur asli ImageNet menggunakan 7x7 conv + MaxPool yang mengurangi
    resolusi dari 224 ke 56 — terlalu agresif untuk citra 32x32 CIFAR-10.
    Adaptasi:.conv1 → 3x3 (stride=1) tanpa MaxPool, lalu layer standar.
    """

    def __init__(self, num_classes: int = 10, pretrained: bool = False):
        super().__init__()
        self.num_classes = num_classes

        # Load pretrained ResNet50 backbone
        if pretrained:
            weights = models.ResNet50_Weights.IMAGENET1K_V1
        else:
            weights = None

        self.backbone = models.resnet50(weights=weights)

        # Adaptasi untuk CIFAR-10: ubah conv1
        self.backbone.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        # Hapus MaxPool (agresif untuk 32x32)
        self.backbone.maxpool = nn.Identity()

        # Replace FC head untuk 10 kelas
        in_features = self.backbone.fc.in_features  # 2048
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes)
        )

        # Track unfrozen layers
        self._frozen = True

    def unfreeze_layers(self, unfreeze_ratio: float = 1.0):
        """
        Unfreeze sebagian layer untuk fine-tuning bertahap.

        Args:
            unfreeze_ratio: 1.0 = unfreeze semua, 0.5 = unfreeze 50% terakhir
        """
        # Freeze semua dulu
        for param in self.backbone.parameters():
            param.requires_grad = False

        # Unfreeze fc head selalu
        for param in self.backbone.fc.parameters():
            param.requires_grad = True

        if unfreeze_ratio >= 1.0:
            # Full unfreeze
            for param in self.backbone.parameters():
                param.requires_grad = True
            self._frozen = False
            return

        # Partial unfreeze: unfreeze layer4 + fc
        # ResNet layer breakdown: conv1, bn1, relu, maxpool, layer1, layer2, layer3, layer4, avgpool, fc
        unfreeze_parts = ["layer4", "fc"]
        for name, module in self.backbone.named_children():
            if name in unfreeze_parts:
                for param in module.parameters():
                    param.requires_grad = True
        self._frozen = False

    def unfreeze_all(self):
        """Unfreeze seluruh model."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        self._frozen = False

    def freeze_all(self):
        """Freeze seluruh model (feature extractor mode)."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        self._frozen = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


# ─── Optional: custom ResNet from scratch (untuk perbandingan) ─────────────────

class BasicBlock(nn.Module):
    """Basic residual block."""
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return self.relu(out)


class ResNetScratch(nn.Module):
    """
    ResNet custom-built dari nol untuk CIFAR-10.
    Versi ringan untuk perbandingan dengan pretrained model.
    """

    def __init__(self, block, layers, num_classes=10):
        super().__init__()
        self.in_channels = 64

        # Input stem — cocok untuk 32x32 CIFAR-10
        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        # NOTE: No MaxPool untuk menjaga resolusi

        self.layer1 = self._make_layer(block, 64, layers[0], stride=1)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        # Weight initialization
        self._init_weights()

    def _make_layer(self, block, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels * block.expansion,
                          1, stride, bias=False),
                nn.BatchNorm2d(out_channels * block.expansion)
            )
        layers = [block(self.in_channels, out_channels, stride, downsample)]
        self.in_channels = out_channels * block.expansion
        layers.extend([block(self.in_channels, out_channels) for _ in range(1, blocks)])
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.constant_(self.fc.bias, 0)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


def resnet20_cifar(num_classes=10):
    """ResNet-20 custom untuk CIFAR-10 (lebih cepat dilatih).
    
    Konfigurasi layer: [3, 3, 3] → Total 20 layers:
      - conv1 (1)
      - layer1: 3 blocks (×2 conv = 6)
      - layer2: 3 blocks (×2 conv = 6)
      - layer3: 3 blocks (×2 conv = 6)
      Total: 1 + 6 + 6 + 6 = 19 conv + 1 FC = 20 layers
    """
    # Use custom ResNetScratch with [3, 3, 3] for CIFAR-10 32x32
    # This creates 3 layers, each with 3 BasicBlocks
    # ResNetScratch uses BasicBlock.expansion=1, so output channels: 64→128→256→512
    return _ResNetScratchForCIFAR(BasicBlock, [3, 3, 3], num_classes)


def resnet32_cifar(num_classes=10):
    """ResNet-32 custom untuk CIFAR-10."""
    return _ResNetScratchForCIFAR(BasicBlock, [5, 5, 5], num_classes)


class _ResNetScratchForCIFAR(nn.Module):
    """
    ResNet custom-built untuk CIFAR-10 (32×32 input).
    Versi ringan untuk perbandingan dengan pretrained model.
    """

    def __init__(self, block, layers, num_classes=10):
        super().__init__()
        self.in_channels = 64

        # Input stem — cocok untuk 32x32 CIFAR-10
        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        # Residual layers (3 layers untuk CIFAR-10)
        self.layer1 = self._make_layer(block, 64, layers[0], stride=1)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256 * block.expansion, num_classes)

        self._init_weights()

    def _make_layer(self, block, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels * block.expansion,
                          1, stride, bias=False),
                nn.BatchNorm2d(out_channels * block.expansion)
            )
        layers = [block(self.in_channels, out_channels, stride, downsample)]
        self.in_channels = out_channels * block.expansion
        layers.extend([block(self.in_channels, out_channels) for _ in range(1, blocks)])
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.constant_(self.fc.bias, 0)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)
