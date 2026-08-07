"""Train models for Crop Recommendation."""
from src.pipeline import train_and_evaluate, save_models, load_models
from src.loader import FEATURE_COLS

if __name__ == '__main__':
    print("Training Crop Recommendation models...")
    model, le = train_and_evaluate()
    save_models(model, le, 'models')
    print("Models saved to models/")
    m2, le2 = load_models('models')
    print(f"Loaded model type: {type(m2).__name__}, label encoder classes: {le2.classes_}")
