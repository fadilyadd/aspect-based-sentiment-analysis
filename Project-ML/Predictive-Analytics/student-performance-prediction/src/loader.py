"""Data loader: synthetic student performance data."""
import numpy as np
import pandas as pd


def load_data(seed=42):
    """Generate 500 synthetic student records with pass/fail labels."""
    rng = np.random.default_rng(seed)
    n = 500

    study_hours = rng.uniform(0, 12, n).round(2)
    sleep_hours = rng.uniform(4, 10, n).round(2)
    attendance = rng.uniform(50, 100, n).round(1)
    previous_grades = rng.uniform(40, 100, n).round(1)
    parental_education = rng.integers(0, 4, n)  # 0=none, 1=high school, 2=college, 3=postgrad
    internet_access = rng.integers(0, 2, n)     # 0=no, 1=yes
    extracurricular = rng.integers(0, 3, n)    # 0=none, 1=sports, 2=clubs

    # Pass probability based on features
    prob = (
        0.06 * study_hours
        + 0.06 * sleep_hours
        + 0.05 * attendance
        + 0.04 * previous_grades
        + 0.08 * parental_education
        + 0.20 * internet_access
        + 0.05 * extracurricular
    ) / 10.0 + 0.2
    prob = np.clip(prob, 0, 1)

    # Binary label with noise
    pass_label = (prob > 0.5).astype(int)

    # Ensure some balance
    n_pass = pass_label.sum()
    n_fail = n - n_pass
    if abs(n_pass - n_fail) > n * 0.3:
        # Re-threshold
        threshold = 0.5
        pass_label = (prob > threshold).astype(int)

    df = pd.DataFrame({
        "study_hours": study_hours,
        "sleep_hours": sleep_hours,
        "attendance": attendance,
        "previous_grades": previous_grades,
        "parental_education": parental_education,
        "internet_access": internet_access,
        "extracurricular": extracurricular,
        "pass": pass_label,
    })
    return df
