"""Training script for Real Estate Price Prediction."""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from src.pipeline import Pipeline


def main():
    pipeline = Pipeline()
    result = pipeline.run()
    
    print("\n--- Training Summary ---")
    print(f"Model: LightGBM Regressor")
    print(f"R2 Score:  {result['metrics']['r2']:.4f}")
    print(f"MAE:       ${result['metrics']['mae']:,.0f}")
    print(f"RMSE:      ${result['metrics']['rmse']:,.0f}")
    print(f"Samples:   {result['stats']['n_samples']}")


if __name__ == '__main__':
    main()
