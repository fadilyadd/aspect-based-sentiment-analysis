"""
src/config.py
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"

DATA_FILE = str(DATA_DIR / "abalone.data")
COLUMNS = ["Sex", "Length", "Diameter", "Height",
           "Whole_weight", "Shucked_weight", "Viscera_weight", "Shell_weight"]

# Age categories based on ring count
AGE_CATEGORIES = {
    "young": lambda r: r <= 8,
    "adult": lambda r: 8 < r <= 11,
    "old": lambda r: r > 11,
}

# Sample features for demo
SAMPLE_FEATURES = {
    "Young male (small)": {
        "Sex": "M", "Length": 0.35, "Diameter": 0.27, "Height": 0.08,
        "Whole_weight": 0.20, "Shucked_weight": 0.08, "Viscera_weight": 0.05, "Shell_weight": 0.06,
    },
    "Adult female (medium)": {
        "Sex": "F", "Length": 0.55, "Diameter": 0.42, "Height": 0.14,
        "Whole_weight": 0.85, "Shucked_weight": 0.36, "Viscera_weight": 0.18, "Shell_weight": 0.24,
    },
    "Old male (large)": {
        "Sex": "M", "Length": 0.70, "Diameter": 0.53, "Height": 0.18,
        "Whole_weight": 1.80, "Shucked_weight": 0.78, "Viscera_weight": 0.42, "Shell_weight": 0.38,
    },
}
