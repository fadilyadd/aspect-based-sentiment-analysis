"""Demo script for Real Estate Price Prediction."""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from src.loader import load_data
from src.models import RealEstatePriceModel


def main():
    print("=" * 60)
    print("Real Estate Price Prediction - Demo")
    print("=" * 60)

    # Load data
    X, y, feature_names = load_data()
    print(f"\nDataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Price range: ${y.min():,} - ${y.max():,}")
    print(f"Mean price: ${y.mean():,.0f}")

    # Load or train model
    model_path = os.path.join(
        os.path.dirname(__file__), 'models', 'real_estate_price.pkl'
    )

    if os.path.exists(model_path):
        print("\nLoading saved model...")
        model = RealEstatePriceModel()
        model.load(model_path)
    else:
        print("\nTraining new model...")
        from src.pipeline import Pipeline
        pipeline = Pipeline()
        pipeline.run()
        model = pipeline.model

    # Sample predictions
    print("\n" + "-" * 60)
    print("Sample Predictions")
    print("-" * 60)

    samples = [
        {
            'name': 'Luxury Mansion',
            'area_sqft': 5000, 'bedrooms': 6, 'bathrooms': 5,
            'location_score': 9.5, 'age_years': 3, 'garage_spaces': 3,
            'pool': 1, 'basement': 1, 'year_built': 2021,
            'lot_size': 1.5, 'stories': 3, 'heating_type': 2,
            'cooling_type': 0,
        },
        {
            'name': 'Suburban Family Home',
            'area_sqft': 2200, 'bedrooms': 4, 'bathrooms': 2,
            'location_score': 7.5, 'age_years': 15, 'garage_spaces': 2,
            'pool': 0, 'basement': 1, 'year_built': 2009,
            'lot_size': 0.40, 'stories': 2, 'heating_type': 0,
            'cooling_type': 0,
        },
        {
            'name': 'Downtown Studio',
            'area_sqft': 650, 'bedrooms': 1, 'bathrooms': 1,
            'location_score': 8.8, 'age_years': 5, 'garage_spaces': 0,
            'pool': 0, 'basement': 0, 'year_built': 2019,
            'lot_size': 0.01, 'stories': 1, 'heating_type': 1,
            'cooling_type': 1,
        },
        {
            'name': 'Rural Farmhouse',
            'area_sqft': 3500, 'bedrooms': 5, 'bathrooms': 3,
            'location_score': 4.0, 'age_years': 60, 'garage_spaces': 4,
            'pool': 1, 'basement': 1, 'year_built': 1964,
            'lot_size': 4.5, 'stories': 2, 'heating_type': 0,
            'cooling_type': 2,
        },
    ]

    import pandas as pd
    for s in samples:
        name = s.pop('name')
        df_sample = pd.DataFrame([s])
        pred = model.predict(df_sample)[0]
        print(f"\n  [{name}]")
        print(f"    Area: {s['area_sqft']} sqft, {s['bedrooms']}BR/{s['bathrooms']}BA")
        print(f"    Predicted Price: ${pred:,.0f}")

    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)


if __name__ == '__main__':
    main()
