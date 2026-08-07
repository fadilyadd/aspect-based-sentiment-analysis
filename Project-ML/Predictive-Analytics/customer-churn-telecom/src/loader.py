"""Data loader for Customer Churn (Telecom)."""
import numpy as np
import pandas as pd

FEATURE_COLS = ['tenure', 'monthly_charges', 'total_charges', 'contract_type',
                'paperless_billing', 'tech_support', 'online_security', 'payment_method']
TARGET_COL = 'churn'


def load_synthetic(n_samples=1000, seed=42):
    rng = np.random.default_rng(seed)
    tenure = rng.integers(0, 73, size=n_samples)
    monthly = rng.normal(65, 30, n_samples)
    total = tenure * monthly + rng.normal(0, 50, n_samples)
    contract = rng.integers(0, 3, size=n_samples)  # 0=mth, 1=1yr, 2=2yr
    paperless = rng.integers(0, 2, size=n_samples)
    tech_support = rng.integers(0, 2, size=n_samples)
    online_security = rng.integers(0, 2, size=n_samples)
    payment = rng.integers(0, 4, size=n_samples)
    churn_prob = (
        0.3 * (contract == 0).astype(float)
        + 0.25 * (tenure < 12).astype(float)
        + 0.2 * (monthly > 70).astype(float)
        + 0.15 * (tech_support == 0).astype(float)
        + 0.1 * (online_security == 0).astype(float)
    )
    churn_labels = (rng.random(n_samples) < churn_prob).astype(int)
    df = pd.DataFrame({
        'tenure': np.clip(tenure, 0, 72),
        'monthly_charges': np.clip(monthly, 18, 120),
        'total_charges': np.clip(total, 18, 9000),
        'contract_type': contract,
        'paperless_billing': paperless,
        'tech_support': tech_support,
        'online_security': online_security,
        'payment_method': payment,
        'churn': churn_labels
    })
    return df


def get_train_test(df, target_col=TARGET_COL):
    from sklearn.model_selection import train_test_split
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
