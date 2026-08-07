"""Synthetic data loader for EN→ID transliteration."""
import numpy as np

SEED = 42

ENGLISH_WORDS = [
    "javascript", "python", "database", "computer", "algorithm",
    "network", "software", "hardware", "browser", "application",
    "interface", "function", "variable", "constant", "parameter",
    "framework", "library", "package", "module", "service",
    "protocol", "channel", "gateway", "router", "server",
    "client", "request", "response", "session", "token",
    "authentication", "authorization", "encryption", "compression", "serialization",
    "benchmark", "optimization", "deployment", "integration", "automation",
    "configuration", "initialization", "compilation", "execution", "debugging",
]


def apply_transliteration(word):
    """Rule-based EN→ID phonetic transliteration."""
    # Character mapping rules
    rules = [
        # (pattern, replacement)
        ("qu", "kw"),
        ("ck", "k"),
        ("ph", "f"),
        ("th", "t"),
        ("sh", "s"),
        ("ch", "ts"),
        ("wh", "w"),
        ("wr", "r"),
        ("gn", "n"),
        ("ps", "s"),
        ("ie", "i"),
        ("ee", "i"),
        ("oo", "u"),
        ("ea", "i"),
        ("ou", "u"),
        ("c(e|i)", "s"),
        ("c", "k"),
        ("j", "dj"),
        ("y", "y"),
        ("x", "ks"),
        ("z", "s"),
        ("q", "k"),
        ("v", "f"),
    ]
    import re
    result = word.lower()
    for pattern, replacement in rules:
        result = re.sub(pattern, replacement, result)

    # Vowel mapping for Indonesian phonetic feel
    result = result.replace("a", "a").replace("e", "e").replace("i", "i")
    result = result.replace("o", "o").replace("u", "u")

    return result


def generate_pairs(n=200):
    rng = np.random.RandomState(SEED)
    en_words, id_words = [], []

    pool = ENGLISH_WORDS * (n // len(ENGLISH_WORDS) + 1)
    rng.shuffle(pool)

    for i in range(n):
        word = pool[i]
        id_word = apply_transliteration(word)
        # Add slight noise to ~15% of words
        if rng.random() < 0.15:
            chars = list(id_word)
            idx = rng.integers(0, len(chars))
            chars[idx] = chr(ord(chars[idx]) + rng.integers(-1, 2))
            id_word = "".join(chars)
        en_words.append(word)
        id_words.append(id_word)

    return en_words, id_words
