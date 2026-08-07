"""Synthetic Indonesian comments loader for hate speech detection."""
import numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42

HATE_KEYWORDS = [
    "babi", "anjing", "bangsat", "kafir", "tolol", "bodoh", "goblok",
    "bacot", "monyet", "kampret", "jancok", "bajingan", "sialan",
    "pantek", "kontol", "memek", "ngewe", "ngentot", "perek",
]
NEUTRAL_KEYWORDS = [
    "selamat", "pagi", "siang", "malam", "terima", "kasih", "bagus",
    "indah", "ramah", "baik", "senang", "berharap", "semoga", "bermanfaat",
    "informasi", "berita", "artikel", "pendapat", "diskusi", "topik",
    "masyarakat", "pemerintah", "negara", "pendidikan", "kesehatan",
]

HATE_TEMPLATES = [
    "dasar {} kamu memang {}",
    "{} banget sih orang kayak {}",
    "aku benci sama kamu yang {}",
    "kamu {} dan tidak punya {}",
    "para {} harusnya pergi dari sini",
    "semua {} itu {}, tidak ada yang bagus",
]

NEUTRAL_TEMPLATES = [
    "selamat {} untuk semua yang {}",
    "{} ini sangat {} untuk kita semua",
    "saya {} dengan berita tentang {}",
    "berita tentang {} sangat {} hari ini",
    "mari kita {} bersama untuk {} yang lebih baik",
    "{} merupakan hal yang sangat {}",
]


def generate(n: int = 400, seed: int = SEED):
    rng = np.random.RandomState(seed)
    texts, labels = [], []

    for i in range(n):
        is_hate = i % 2 == 0
        if is_hate:
            tpl = rng.choice(HATE_TEMPLATES)
            kw1 = rng.choice(HATE_KEYWORDS)
            kw2 = rng.choice(HATE_KEYWORDS + NEUTRAL_KEYWORDS)
            kw3 = rng.choice(HATE_KEYWORDS)
            text = tpl.format(kw1, kw2, kw3) if tpl.count("{}") == 3 else tpl.format(kw1, kw2)
            labels.append("hate")
        else:
            tpl = rng.choice(NEUTRAL_TEMPLATES)
            kw1 = rng.choice(NEUTRAL_KEYWORDS)
            kw2 = rng.choice(NEUTRAL_KEYWORDS)
            kw3 = rng.choice(NEUTRAL_KEYWORDS)
            text = tpl.format(kw1, kw2, kw3) if tpl.count("{}") == 3 else tpl.format(kw1, kw2)
            labels.append("no_hate")
        texts.append(text)

    return texts, labels


def load_data():
    return generate(n=400, seed=SEED)
