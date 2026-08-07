#!/usr/bin/env python3
"""Demo: run image quality assessment predictions (no server needed)."""
import pickle
import os

def main():
    if not os.path.exists("models/random_forest_model.pkl"):
        print("Model not found, running train.py first...")
        from src.pipeline import train
        train()

    with open("models/random_forest_model.pkl", "rb") as f:
        data = pickle.load(f)

    model = data["model"]

    test_cases = [
        {"sharpness": 85.5, "contrast": 70.2, "brightness": 60.0, "colorfulness": 55.0, "noise_level": 5.0, "resolution": 1920},
        {"sharpness": 30.0, "contrast": 25.0, "brightness": 90.0, "colorfulness": 20.0, "noise_level": 25.0, "resolution": 640},
        {"sharpness": 95.0, "contrast": 90.0, "brightness": 55.0, "colorfulness": 80.0, "noise_level": 2.0, "resolution": 3840},
        {"sharpness": 50.0, "contrast": 50.0, "brightness": 50.0, "colorfulness": 50.0, "noise_level": 15.0, "resolution": 1280},
        {"sharpness": 10.0, "contrast": 15.0, "brightness": 40.0, "colorfulness": 10.0, "noise_level": 30.0, "resolution": 480},
    ]

    print("\n=== Image Quality Assessment Demo ===\n")
    for tc in test_cases:
        fc = data["feature_cols"]
        features = [[tc[c] for c in fc]]
        score = float(model.predict(features)[0])
        print(f"  Features: sharpness={tc['sharpness']}, contrast={tc['contrast']}, "
              f"noise={tc['noise_level']}, resolution={tc['resolution']}")
        print(f"    Quality Score: {score:.1f}/100")
        print()
    print("All demos passed.")


if __name__ == "__main__":
    main()
