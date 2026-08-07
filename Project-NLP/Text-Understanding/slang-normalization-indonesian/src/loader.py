"""Synthetic slang-formal pairs."""
import numpy as np
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

PAIRS = [
    ("gw mau ke sana", "saya ingin ke sana"),
    ("lo udah makan blm", "kamu sudah makan belum"),
    ("gak tau sih gw", "tidak tahu sih saya"),
    ("kalo gitu kita pergi aja", "kalau begitu kita pergi saja"),
    ("trs gimana lanjutannya", "terus bagaimana lanjutannya"),
    ("makasih bgt ya", "terima kasih sekali ya"),
    ("cepet banget sih lo", "cepat sekali sih kamu"),
    ("gpp santai aja", "tidak apa-apa santai saja"),
    ("org itu baik bgt", "orang itu baik sekali"),
    ("duitnya banyak bgt", "uangnya banyak sekali"),
    ("gw lg dmn", "saya sedang di mana"),
    ("klo kmrn km ke sana", "kalau kemarin kamu ke sana"),
    ("besok kita ketemuan ya", "besok kita bertemu ya"),
    ("thanks udh bantuin", "terima kasih sudah membantu"),
    ("knp lo galak bgt", "kenapa kamu galak sekali"),
    ("dia temen gw", "dia teman saya"),
    ("gw beli hp baru", "saya beli telepon baru"),
    ("lo tau gak", "kamu tahu tidak"),
    ("coba liat ini", "coba lihat ini"),
    ("dpt kerjaan baru", "dapat pekerjaan baru"),
    ("skrg udh malem", "sekarang sudah malam"),
    ("gw jg males", "saya juga malas"),
    ("bener lo bilang", "benar kamu bilang"),
    ("hrs gmn nih", "harus bagaimana ini"),
    ("plis dong bantu", "tolong saja bantu"),
    ("gw doang yg blm", "saya saja yang belum"),
    ("gue mo balik", "saya ingin balik"),
    ("thanks ya", "terima kasih ya"),
    ("lo beneran gak marah", "kamu benar-benar tidak marah"),
    ("bgs bgt hasilnya", "bagus sekali hasilnya"),
]


def load_data():
    fp = DATA_DIR / "slang_pairs.csv"
    if fp.exists():
        df = pd.read_csv(fp)
        return df["slang"].tolist(), df["formal"].tolist()
    s, f = zip(*PAIRS)
    pd.DataFrame({"slang": list(s), "formal": list(f)}).to_csv(fp, index=False)
    return list(s), list(f)
