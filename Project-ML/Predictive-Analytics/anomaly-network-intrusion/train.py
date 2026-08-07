"""Train models for Network Intrusion Anomaly Detection."""
from src.pipeline import train_and_evaluate, save_models, load_models

if __name__ == '__main__':
    print("Training Network Intrusion models...")
    model = train_and_evaluate()
    save_models(model, 'models')
    print("Models saved to models/")
    m2 = load_models('models')
    print(f"Loaded model type: {type(m2).__name__}")
