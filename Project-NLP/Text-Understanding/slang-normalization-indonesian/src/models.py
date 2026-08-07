"""Indonesian slang normalization via dictionary + RandomForest classifier."""
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Indonesian slang -> formal dictionary
SLANG_DICT = {
    "gw": "saya", "gue": "saya", "aku": "saya",
    "lo": "kamu", "lu": "kamu", "elo": "kamu",
    "gak": "tidak", "ga": "tidak", "nggak": "tidak", "ngga": "tidak", "tdk": "tidak",
    "udah": "sudah", "udh": "sudah", "dah": "sudah", "sdh": "sudah",
    "belom": "belum", "blm": "belum", "belom": "belum",
    "kalo": "kalau", "klo": "kalau", "klu": "kalau",
    "gimana": "bagaimana", "gmn": "bagaimana", "gmna": "bagaimana",
    "trs": "terus", "trus": "terus",
    "bgt": "sekali", "banget": "sekali", "bngt": "sekali",
    "makasih": "terima kasih", "thanks": "terima kasih", "thx": "terima kasih",
    "mksh": "terima kasih",
    "mau": "ingin", "mo": "ingin", "mw": "ingin",
    "bisa": "dapat", "bs": "dapat",
    "gpp": "tidak apa-apa", "gapapa": "tidak apa-apa",
    "btw": "ngomong-ngomong", "by the way": "ngomong-ngomong",
    "cepet": "cepat", "cpt": "cepat",
    "dgn": "dengan", "sm": "dengan", "sama": "dengan",
    "aja": "saja", "aj": "saja",
    "emg": "memang", "emang": "memang",
    "kek": "seperti", "kyk": "seperti", "kaya": "seperti",
    "tau": "tahu", "tw": "tahu",
    "liat": "lihat", "lt": "lihat",
    "dpt": "dapat",
    "skrg": "sekarang", "skg": "sekarang", "now": "sekarang",
    "kmrn": "kemarin", "kemaren": "kemarin",
    "besok": "besok", "bsk": "besok",
    "org": "orang", "orng": "orang",
    "temen": "teman", "tmn": "teman",
    "bgs": "bagus", "bgs": "bagus",
    "jg": "juga", "jga": "juga",
    "bli": "beli",
    "jual": "jual",
    "duit": "uang", "duid": "uang", "duitnya": "uangnya",
    "doang": "saja",
    "doang": "saja",
    "asik": "asyik", "asik": "menyenangkan",
    "dongs": "dong",
    "pls": "tolong", "plis": "tolong", "tolong": "tolong",
    "bener": "benar", "bnr": "benar", "beneran": "benar-benar",
    "salah": "salah",
    "knp": "kenapa", "knpa": "kenapa", "why": "kenapa",
    "kpn": "kapan", "kapan": "kapan",
    "dimana": "di mana", "dmn": "di mana",
    "coba": "coba",
    "hp": "telepon", "hape": "telepon",
    "kirim": "kirim",
    "dong": "saja",
    "lg": "sedang",
    "km": "kamu",
    "gitu": "begitu",
    "yg": "yang",
    "hrs": "harus",
    "nih": "ini",
    "malem": "malam",
    "males": "malas",
    "bantuin": "membantu",
    "kerjaan": "pekerjaan",
    "ketemuan": "bertemu",
}


def normalize_text(text: str) -> str:
    tokens = text.split()
    out = []
    for tok in tokens:
        key = tok.lower().strip(".,!?")
        if key in SLANG_DICT:
            replacement = SLANG_DICT[key]
            # Preserve original capitalization
            if tok[0].isupper():
                replacement = replacement.capitalize()
            out.append(replacement)
        else:
            out.append(tok)
    return " ".join(out)


def train(X: list[str], y: list[str], seed: int = 42):
    vec = TfidfVectorizer(max_features=200)
    Xv = vec.fit_transform(X)
    rf = RandomForestClassifier(n_estimators=50, random_state=seed)
    rf.fit(Xv, y)
    joblib.dump(vec, MODELS_DIR / "vec.pkl")
    joblib.dump(rf, MODELS_DIR / "rf.pkl")
    return vec, rf


def load():
    vec = joblib.load(MODELS_DIR / "vec.pkl")
    rf = joblib.load(MODELS_DIR / "rf.pkl")
    return vec, rf


def predict_with_model(text: str, vec, rf) -> dict:
    """Use dictionary first, then fall back to model."""
    normalized = normalize_text(text)
    # Model confidence on the normalized form
    Xv = vec.transform([normalized])
    proba = rf.predict_proba(Xv)[0]
    pred = rf.predict(Xv)[0]
    return {
        "slang_text": text,
        "formal_text": normalized,
        "model_pred": str(pred),
        "confidence": round(float(np.max(proba)), 3),
    }
