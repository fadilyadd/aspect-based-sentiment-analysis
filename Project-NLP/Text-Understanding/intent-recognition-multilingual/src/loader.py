"""Synthetic multilingual intent-language queries."""
import numpy as np
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# (query, intent, language)
QUERIES = [
    # Indonesian
    ("halo apa kabar", "greeting", "id"),
    ("selamat pagi", "greeting", "id"),
    ("saya mau pesan tiket", "booking", "id"),
    ("tolong booking hotel", "booking", "id"),
    ("info tentang produk ini", "info_request", "id"),
    ("berapa harganya", "info_request", "id"),
    ("saya kecewa dengan layanan", "complaint", "id"),
    ("ini sangat buruk", "complaint", "id"),
    ("terima kasih banyak", "thanks", "id"),
    ("makasih ya", "thanks", "id"),
    ("sampai jumpa", "goodbye", "id"),
    ("sampai nanti", "goodbye", "id"),
    # English
    ("hello how are you", "greeting", "en"),
    ("good morning", "greeting", "en"),
    ("i want to book a flight", "booking", "en"),
    ("please reserve a table", "booking", "en"),
    ("tell me about this product", "info_request", "en"),
    ("what is the price", "info_request", "en"),
    ("this service is terrible", "complaint", "en"),
    ("i am very disappointed", "complaint", "en"),
    ("thank you so much", "thanks", "en"),
    ("thanks a lot", "thanks", "en"),
    ("goodbye", "goodbye", "en"),
    ("see you later", "goodbye", "en"),
    # French
    ("bonjour comment allez vous", "greeting", "fr"),
    ("salut", "greeting", "fr"),
    ("je voudrais reserver", "booking", "fr"),
    ("reservation pour deux", "booking", "fr"),
    ("information sur ce produit", "info_request", "fr"),
    ("quel est le prix", "info_request", "fr"),
    ("c'est inacceptable", "complaint", "fr"),
    ("je suis tres deçu", "complaint", "fr"),
    ("merci beaucoup", "thanks", "fr"),
    ("merci bien", "thanks", "fr"),
    ("au revoir", "goodbye", "fr"),
    ("a bientot", "goodbye", "fr"),
    # Spanish
    ("hola como estas", "greeting", "es"),
    ("buenos dias", "greeting", "es"),
    ("quiero reservar", "booking", "es"),
    ("reservar una mesa", "booking", "es"),
    ("informacion sobre el producto", "info_request", "es"),
    ("cual es el precio", "info_request", "es"),
    ("esto es inaceptable", "complaint", "es"),
    ("estoy muy decepcionado", "complaint", "es"),
    ("muchas gracias", "thanks", "es"),
    ("gracias", "thanks", "es"),
    ("adios", "goodbye", "es"),
    ("hasta luego", "goodbye", "es"),
]


def load_data():
    fp = DATA_DIR / "queries.csv"
    if fp.exists():
        df = pd.read_csv(fp)
        return df["query"].tolist(), df["intent"].tolist(), df["language"].tolist()
    q, i, l = zip(*QUERIES)
    pd.DataFrame({"query": list(q), "intent": list(i), "language": list(l)}).to_csv(fp, index=False)
    return list(q), list(i), list(l)