#!/usr/bin/env python3
"""
predict.py — Inference script untuk klasifikasi gambar CIFAR-10.

Usage:
    python predict.py --model outputs/checkpoints/best_model.pt --image path/to/image.jpg
    python predict.py --model outputs/checkpoints/best_model.pt --batch-dir data/test_images/
    python predict.py --model outputs/checkpoints/best_model.pt --image path/to/image.jpg --top-k 3
"""

import argparse
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
import pandas as pd

from models.resnet import ResNet50CIFAR
from models.efficientnet import EfficientNetCIFAR
from src.utils import load_model, get_device, CIFAR10_CLASSES

# CIFAR-10 class labels
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


def parse_args():
    parser = argparse.ArgumentParser(description="CIFAR-10 Image Classification Inference")
    parser.add_argument("--model", type=str, required=True,
                        help="Path ke file model checkpoint (.pt)")
    parser.add_argument("--image", type=str, default=None,
                        help="Path ke gambar input (gambar tunggal)")
    parser.add_argument("--batch-dir", type=str, default=None,
                        help="Path ke direktori gambar (batch inference)")
    parser.add_argument("--top-k", type=int, default=1,
                        help="Tampilkan top-k prediksi")
    parser.add_argument("--output", type=str, default=None,
                        help="Path output CSV untuk batch inference")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device (cuda/cpu)")
    parser.add_argument("--model-type", type=str, default="resnet50",
                        choices=["resnet50", "efficientnet_b0"],
                        help="Tipe arsitektur model")
    return parser.parse_args()


def preprocess_image(image_path: str, size: int = 32):
    """Load dan preprocess satu gambar untuk inferensi."""
    from torchvision import transforms

    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.491, 0.482, 0.447],
            std=[0.247, 0.243, 0.261]
        ),
    ])

    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0)  # Add batch dimension
    return tensor


def predict_single(model, image_tensor, device, top_k: int = 1):
    """Prediksi satu gambar."""
    model.eval()
    with torch.no_grad():
        image_tensor = image_tensor.to(device)
        outputs = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)

        top_probs, top_indices = torch.topk(probabilities, k=top_k, dim=1)
        top_probs = top_probs.cpu().numpy()[0]
        top_indices = top_indices.cpu().numpy()[0]

    results = []
    for prob, idx in zip(top_probs, top_indices):
        results.append({"class": CIFAR10_CLASSES[idx], "probability": float(prob)})
    return results


def predict_batch(model, image_dir: str, device, top_k: int = 1):
    """Prediksi batch gambar dari direktori."""
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_paths = [
        p for p in Path(image_dir).iterdir()
        if p.suffix.lower() in image_extensions
    ]

    if not image_paths:
        print(f"[WARNING] No images found in {image_dir}")
        return []

    print(f"[INFO] Found {len(image_paths)} images. Processing...")
    results = []

    for img_path in image_paths:
        try:
            tensor = preprocess_image(str(img_path)).to(device)
            preds = predict_single(model, tensor, device, top_k=top_k)
            results.append({
                "filename": img_path.name,
                "predicted_class": preds[0]["class"],
                "confidence": preds[0]["probability"],
                "top_predictions": preds,
            })
        except Exception as e:
            print(f"[ERROR] Failed on {img_path.name}: {e}")
            results.append({
                "filename": img_path.name,
                "predicted_class": "ERROR",
                "confidence": 0.0,
                "top_predictions": [],
            })

    return results


def visualize_prediction(image_path: str, predictions: list):
    """Tampilkan gambar dengan hasil prediksi."""
    image = Image.open(image_path).convert("RGB")

    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    ax.imshow(image)
    ax.axis("off")

    title = "\n".join(
        f"{i+1}. {p['class']}: {p['probability']:.2%}"
        for i, p in enumerate(predictions)
    )
    ax.set_title(f"Predictions:\n{title}", fontsize=11, loc="left")
    plt.tight_layout()
    plt.show()


def main():
    args = parse_args()

    device = get_device(args.device)
    print(f"[INFO] Using device: {device}")

    # Load model
    print(f"[INFO] Loading model from: {args.model}")
    model = load_model(args.model, args.model_type, num_classes=10, device=device)
    model.eval()

    # Single image inference
    if args.image:
        print(f"[INFO] Processing: {args.image}")
        image_tensor = preprocess_image(args.image)
        predictions = predict_single(model, image_tensor, device, top_k=args.top_k)

        print("\n" + "=" * 40)
        print("  PREDIKSI HASIL")
        print("=" * 40)
        for i, pred in enumerate(predictions):
            print(f"  #{i+1}: {pred['class']:>10} | Confidence: {pred['probability']:.4f}")
        print("=" * 40)

        if args.top_k <= 3:
            visualize_prediction(args.image, predictions)

    # Batch inference
    elif args.batch_dir:
        print(f"[INFO] Batch processing: {args.batch_dir}")
        results = predict_batch(model, args.batch_dir, device, top_k=args.top_k)

        if results:
            output_csv = args.output or os.path.join(args.batch_dir, "predictions.csv")
            output_df = pd.DataFrame(results)
            output_df.to_csv(output_csv, index=False)
            print(f"[DONE] Results saved to: {output_csv}")
            print(output_df.to_string(index=False))
    else:
        print("[ERROR] Harap specify --image atau --batch-dir")


if __name__ == "__main__":
    main()
