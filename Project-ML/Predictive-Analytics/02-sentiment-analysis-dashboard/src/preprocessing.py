"""
Preprocessing Pipeline — Indonesian Text Cleaning & Normalization
Author: Fadil Iyad Rofid
"""

import re
import string
from typing import Optional

# Indonesian slang dictionary (sample)
SLANG_MAP: dict[str, str] = {
    "gpp": "tidak apa apa",
    "tdk": "tidak",
    "bgt": "banget",
    "bgu": "bangu",
    "dgn": "dengan",
    "dr": "dari",
    "utk": "untuk",
    "yg": "yang",
    "sdh": "sudah",
    "blm": "belum",
    "jd": "jadi",
    "sdg": "sedang",
    "krn": "karena",
    "sm": "sama",
    "smg": "semoga",
    "btw": "omong omong",
    "lol": "tertawa",
    "wkwk": "tertawa",
    "hehe": "senang",
    "haha": "tertawa",
    "mantap": "bagus",
    "bestie": "teman dekat",
    "follower": "pengikut",
    "viral": "menyebar luas",
    "auto": "otomatis",
    "cuan": "keuntungan",
    "jual": "menjual",
    "beli": "membeli",
    "cod": "bayar saat terima",
    "etan": "estetika",
    "rec": "rekomendasi",
    "recs": "rekomendasi",
    "fyp": "for you page",
    "ootd": "outfit of the day",
    "skincare": "perawatan kulit",
    "glowup": "perubahan positif",
    "mager": "malas gerak",
    "panik": "cemas",
    "jir": "aduh",
    "cuk": "aduh",
    "sir": "aduh",
}


def lowercase(text: str) -> str:
    return text.lower()


def remove_urls(text: str) -> str:
    return re.sub(r"https?://\S+|www\.\S+", "", text)


def remove_mentions(text: str) -> str:
    return re.sub(r"@\w+", "", text)


def remove_hashtags(text: str) -> str:
    return re.sub(r"#\w+", "", text)


def remove_html_tags(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text)


def remove_emojis(text: str) -> str:
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"  # emoticons
        "\U0001F300-\U0001F5FF"  # symbols & pictographs
        "\U0001F680-\U0001F6FF"  # transport & map symbols
        "\U0001F700-\U0001F77F"  # alchemical symbols
        "\U0001F780-\U0001F7FF"  # Geometric Shapes Extended
        "\U0001F800-\U0001F8FF"  # Supplemental Arrows-C
        "\U0001F900-\U0001F9FF"  # Supplemental Symbols and Pictographs
        "\U0001FA00-\U0001FA6F"  # Chess Symbols
        "\U0001FA70-\U0001FAFF"  # Symbols and Pictographs Extended-A
        "\U00002702-\U000027B0"  # Dingbats
        "\U000024C2-\U0001F251"
        "]+",
        re.UNICODE,
    )
    return emoji_pattern.sub("", text)


def remove_special_chars(text: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_slang(text: str) -> str:
    words = text.split()
    normalized = [SLANG_MAP.get(w, w) for w in words]
    return " ".join(normalized)


def remove_numbers(text: str) -> str:
    return re.sub(r"\d+", "", text)


def remove_extra_whitespace(text: str) -> str:
    return " ".join(text.split())


def clean_text(text: str, remove_emoji: bool = True) -> str:
    """
    Full preprocessing pipeline for Indonesian text.

    Args:
        text: Input raw text
        remove_emoji: Whether to strip emojis

    Returns:
        Cleaned, normalized text string
    """
    if not isinstance(text, str):
        return ""

    text = lowercase(text)
    text = remove_html_tags(text)
    text = remove_urls(text)
    text = remove_mentions(text)
    text = remove_hashtags(text)

    if remove_emoji:
        text = remove_emojis(text)

    text = normalize_slang(text)
    text = remove_special_chars(text)
    text = remove_extra_whitespace(text)

    return text
