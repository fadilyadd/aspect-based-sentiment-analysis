import numpy as np
import pandas as pd
import os


def generate_synthetic_data():
    """
    Generate synthetic drug consumption data based on UCI Drug Consumption dataset.
    1885 records with personality traits and drug use history.
    """
    np.random.seed(42)
    n = 1885

    # Age group encoding (from UCI dataset):
    # 0.21 = 18-24, 0.43 = 25-34, 0.57 = 35-44, 0.71 = 45-54, 0.86 = 55-64, 1.0 = 65+
    age_values = [0.21, 0.43, 0.57, 0.71, 0.86, 1.0]
    age_probs = [0.25, 0.30, 0.25, 0.12, 0.06, 0.02]

    # Gender: 0=Male, 1=Female
    genders = np.random.choice([0, 1], size=n, p=[0.55, 0.45])

    # Education level (0-1 continuous like the UCI dataset)
    education = np.clip(np.random.normal(0.5, 0.25, n), 0, 1)

    # Country (0-1 continuous)
    country = np.clip(np.random.normal(0.5, 0.2, n), 0, 1)

    # Ethnicity (0-1 continuous)
    ethnicity = np.clip(np.random.normal(0.85, 0.1, n), 0, 1)

    # Personality traits (NSC model - typical personality test scores, -0.5 to +0.5 range)
    neuroticism = np.clip(np.random.normal(0.0, 0.25, n), -0.5, 0.5)
    extraversion = np.clip(np.random.normal(0.0, 0.25, n), -0.5, 0.5)
    openness = np.clip(np.random.normal(0.0, 0.25, n), -0.5, 0.5)
    agreeableness = np.clip(np.random.normal(0.0, 0.25, n), -0.5, 0.5)
    conscientiousness = np.clip(np.random.normal(0.0, 0.25, n), -0.5, 0.5)
    impulsiveness = np.clip(np.random.normal(0.0, 0.25, n), -0.5, 0.5)
    sensation_seeing = np.clip(np.random.normal(0.0, 0.25, n), -0.5, 0.5)

    # Consumption indicators
    # Caffeine: 0=Never, 1=CL0 (used once), 2=CL1, 3=CL2, 4=CL3, 5=CL4 (used regularly)
    caffeine = np.random.choice([0, 1, 2, 3, 4, 5], size=n, p=[0.02, 0.03, 0.10, 0.25, 0.35, 0.25])

    # Chocolate: 0=Never, 1=CL0, 2=CL1, 3=CL2, 4=CL3, 5=CL4
    chocolate = np.random.choice([0, 1, 2, 3, 4, 5], size=n, p=[0.01, 0.02, 0.05, 0.20, 0.40, 0.32])

    # Determine drug_use_class based on personality and substance use
    # Higher neuroticism, higher impulsiveness, lower conscientiousness → higher drug use risk
    risk_score = (
        0.3 * neuroticism +
        0.2 * impulsiveness +
        0.15 * sensation_seeing -
        0.2 * conscientiousness +
        0.1 * age_values[0] if n > 0 else 0
    )

    # Normalize and add noise
    risk_score = np.clip(risk_score + np.random.normal(0, 0.2, n), -1, 1)

    # Map age from probabilities
    ages = np.array([np.random.choice(age_values, p=age_probs) for _ in range(n)])
    # Adjust risk based on age
    risk_score += (ages - 0.5) * -0.3  # younger = higher risk

    # Drug use class: 0=non-user, 1=ever-user, 2=recent-user
    drug_use_class = np.zeros(n, dtype=int)
    for i in range(n):
        if risk_score[i] < -0.2:
            drug_use_class[i] = 0  # non-user
        elif risk_score[i] < 0.3:
            drug_use_class[i] = 1  # ever-user (tried in past)
        else:
            drug_use_class[i] = 2  # recent-user

    # Ensure distribution roughly matches expected proportions
    target_counts = {0: int(n * 0.35), 1: int(n * 0.40), 2: int(n * 0.25)}
    while True:
        counts = {0: (drug_use_class == 0).sum(),
                  1: (drug_use_class == 1).sum(),
                  2: (drug_use_class == 2).sum()}
        if counts[0] == target_counts[0] and counts[1] == target_counts[1] and counts[2] == target_counts[2]:
            break
        # Adjust by reassigning outliers
        for i in range(n):
            if drug_use_class[i] == 0 and counts[0] > target_counts[0]:
                if risk_score[i] > -0.3:
                    drug_use_class[i] = 1
                    counts = {0: (drug_use_class == 0).sum(),
                              1: (drug_use_class == 1).sum(),
                              2: (drug_use_class == 2).sum()}
            elif drug_use_class[i] == 2 and counts[2] > target_counts[2]:
                if risk_score[i] < 0.2:
                    drug_use_class[i] = 1
                    counts = {0: (drug_use_class == 0).sum(),
                              1: (drug_use_class == 1).sum(),
                              2: (drug_use_class == 2).sum()}
        break

    df = pd.DataFrame({
        'Age': np.round(ages, 4),
        'Gender': genders,
        'Education': np.round(education, 4),
        'Country': np.round(country, 4),
        'Ethnicity': np.round(ethnicity, 4),
        'Neuroticism': np.round(neuroticism, 4),
        'Extraversion': np.round(extraversion, 4),
        'Openness': np.round(openness, 4),
        'Agreeableness': np.round(agreeableness, 4),
        'Conscientiousness': np.round(conscientiousness, 4),
        'Impulsiveness': np.round(impulsiveness, 4),
        'SensationSeeing': np.round(sensation_seeing, 4),
        'Caffeine': caffeine,
        'Chocolate': chocolate,
        'drug_use_class': drug_use_class,
    })

    return df


def load_data():
    """
    Load drug consumption data from CSV or generate synthetic data.
    Returns X, y, and feature_names.
    """
    data_path = os.path.join(os.path.dirname(__file__), 'data', 'dataset.csv')

    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
    else:
        df = generate_synthetic_data()
        os.makedirs(os.path.dirname(data_path), exist_ok=True)
        df.to_csv(data_path, index=False)

    # Feature columns (exclude target)
    feature_cols = ['Age', 'Gender', 'Education', 'Country', 'Ethnicity',
                    'Neuroticism', 'Extraversion', 'Openness', 'Agreeableness',
                    'Conscientiousness', 'Impulsiveness', 'SensationSeeing',
                    'Caffeine', 'Chocolate']
    feature_names = feature_cols

    X = df[feature_cols].values
    y = df['drug_use_class'].values

    return X, y, list(feature_names)


def load_raw():
    """Load raw DataFrame."""
    data_path = os.path.join(os.path.dirname(__file__), 'data', 'dataset.csv')

    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
    else:
        df = generate_synthetic_data()
        os.makedirs(os.path.dirname(data_path), exist_ok=True)
        df.to_csv(data_path, index=False)

    return df
