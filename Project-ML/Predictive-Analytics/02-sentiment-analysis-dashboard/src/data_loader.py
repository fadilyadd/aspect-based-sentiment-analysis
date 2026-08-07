"""
Data Loader — Load & split Indonesian sentiment dataset
Author: Fadil Iyad Rofid
"""

import os
import sys
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd

# ── Label maps ─────────────────────────────────────────────────────────────────
_LABEL_DESCRIPTIONS: dict[int, str] = {
    0: "negatif",
    1: "positif",
    2: "netral",
}

_LABEL_EMOJI: dict[int, str] = {
    0: "❌ Negatif",
    1: "✅ Positif",
    2: "➖ Netral",
}


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize column names across different dataset formats.

    Expected output columns: 'text', 'sentiment'
    """
    column_map = {
        "tweet": "text",
        "Tweet": "text",
        "content": "text",
        "texts": "text",
        "review": "text",
        "sentence": "text",
        "label": "sentiment",
        "Label": "sentiment",
        "sentiments": "sentiment",
        "sentiment_label": "sentiment",
        "label_text": "sentiment",
        "HS": "sentiment",  # hate speech datasets
        "TR": "sentiment",
        "label_text": "sentiment",
        "_split": "split",
    }

    df.columns = [column_map.get(str(col).strip(), str(col).strip()) for col in df.columns]

    # Map numeric labels to sentiment strings
    if "sentiment" in df.columns:
        df["sentiment"] = df["sentiment"].map(
            lambda x: _LABEL_DESCRIPTIONS.get(int(x), str(x))
            if str(x).isdigit() or isinstance(x, (int, float))
            else str(x)
        )

    return df


def load_raw_csv(data_dir: str) -> pd.DataFrame:
    """
    Load all CSV files from a directory and concatenate.

    Args:
        data_dir: Directory containing CSV files

    Returns:
        Combined DataFrame with standardized columns
    """
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Data directory not found: {data_dir}\n"
            f"Run: python data/download.py  or  python -m data.download"
        )

    csv_files = list(data_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in: {data_dir}\n"
            f"Run: python data/download.py  or  python -m data.download"
        )

    dfs = []
    for filepath in csv_files:
        df = pd.read_csv(filepath)
        df["_source_file"] = filepath.name
        dfs.append(df)

    combined = pd.concat(dfs, ignore_index=True)
    combined = standardize_columns(combined)
    return combined


def download_and_load(
    dest_path: str = "data/raw",
    source: str = "auto",
) -> Tuple[pd.DataFrame, str]:
    """
    Download dataset then load it — one-step convenience function.

    Args:
        dest_path: Directory to save the raw CSV
        source: "auto" | "huggingface" | "kaggle" | "synthetic"

    Returns:
        (DataFrame, source_name)
    """
    # Import here to avoid hard dependency on datasets when not needed
    from data.download import download

    csv_path, source_name = download(dest_path=dest_path, source=source)
    df = pd.read_csv(csv_path)
    df = standardize_columns(df)
    return df, source_name


def load_and_prepare(
    data_path: str = "data/processed/dataset.csv",
    test_size: float = 0.1,
    val_size: float = 0.1,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load dataset from a single CSV and split into train/val/test.

    Args:
        data_path: Path to processed CSV file
        test_size: Proportion for test set
        val_size: Proportion for validation set (relative to train+val)
        random_state: Random seed

    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    df = pd.read_csv(data_path)

    # First split: train+val vs test
    val_ratio = val_size / (1 - test_size)

    train_val = df.sample(frac=1 - test_size, random_state=random_state)
    test = df.drop(train_val.index)

    train = train_val.sample(frac=1 - val_ratio, random_state=random_state)
    val = train_val.drop(train.index)

    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def explore_dataset(df: pd.DataFrame) -> dict:
    """
    Generate quick EDA summary statistics.

    Args:
        df: DataFrame with 'text' and 'sentiment' columns

    Returns:
        Dictionary of summary statistics
    """
    result = {
        "total_rows": len(df),
        "columns": list(df.columns),
        "missing_text": int(df["text"].isna().sum()) if "text" in df.columns else 0,
        "missing_sentiment": int(df["sentiment"].isna().sum()) if "sentiment" in df.columns else 0,
    }

    if "sentiment" in df.columns:
        dist = df["sentiment"].value_counts()
        result["sentiment_distribution"] = {
            str(k): int(v) for k, v in dist.items()
        }
        result["sentiment_pct"] = {
            str(k): round(v / len(df) * 100, 1) for k, v in dist.items()
        }

    if "text" in df.columns:
        text_len = df["text"].dropna().str.len()
        word_count = df["text"].dropna().str.split().str.len()
        result["avg_text_length"] = round(text_len.mean(), 1)
        result["max_text_length"] = int(text_len.max())
        result["min_text_length"] = int(text_len.min())
        result["avg_word_count"] = round(word_count.mean(), 1)
        result["max_word_count"] = int(word_count.max())

    return result


def print_dataset_report(df: pd.DataFrame, title: str = "Indonesian Sentiment Dataset") -> None:
    """
    Print a formatted dataset report to stdout.

    Args:
        df: DataFrame with 'text' and 'sentiment' columns
        title: Report title
    """
    stats = explore_dataset(df)

    sep = "=" * 60
    print(f"\n{sep}")
    print(f"  📊 {title}")
    print(sep)
    print(f"  Total rows     : {stats['total_rows']:,}")
    print(f"  Columns        : {', '.join(stats['columns'])}")
    print(f"  Missing text  : {stats['missing_text']}")
    print()

    if "sentiment_distribution" in stats:
        print("  📈 Label Distribution:")
        for label, count in sorted(stats["sentiment_distribution"].items()):
            pct = stats["sentiment_pct"].get(label, 0)
            bar = "█" * int(pct / 2)
            emoji = _LABEL_EMOJI.get(label, label)
            print(f"    {emoji}  {str(label):10s} {count:>6,} ({pct:>5.1f}%) {bar}")

    print()
    if "avg_text_length" in stats:
        print(f"  📏 Text Length Stats:")
        print(f"    Avg chars : {stats['avg_text_length']}")
        print(f"    Max chars : {stats['max_text_length']}")
        print(f"    Min chars : {stats['min_text_length']}")
        print(f"    Avg words : {stats['avg_word_count']}")
        print(f"    Max words : {stats['max_word_count']}")

    print()
    print("  📝 Sample Rows (first 3):")
    for i, row in df.head(3).iterrows():
        text_preview = str(row["text"])[:80] + "..." if len(str(row["text"])) > 80 else str(row["text"])
        sentiment = row.get("sentiment", "?")
        print(f"    [{i}] [{sentiment}] {text_preview}")

    print(sep)
