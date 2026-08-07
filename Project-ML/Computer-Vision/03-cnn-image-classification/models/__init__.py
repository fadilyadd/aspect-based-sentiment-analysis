"""models/ — CNN model architectures."""

from .resnet import ResNet50CIFAR
from .efficientnet import EfficientNetCIFAR

__all__ = ["ResNet50CIFAR", "EfficientNetCIFAR"]
