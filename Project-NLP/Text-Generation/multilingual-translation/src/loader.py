"""Synthetic EN-ID parallel corpus loader."""
import numpy as np

SEED = 42

EN_ID = {
    "hello": "halo", "goodbye": "selamat tinggal", "yes": "ya", "no": "tidak",
    "thank": "terima", "you": "kamu", "please": "tolong", "sorry": "maaf",
    "good": "baik", "bad": "buruk", "big": "besar", "small": "kecil",
    "new": "baru", "old": "lama", "happy": "senang", "sad": "sedih",
    "i": "saya", "we": "kami", "they": "mereka", "he": "dia", "she": "dia",
    "am": "adalah", "is": "adalah", "are": "adalah", "was": "adalah", "were": "adalah",
    "have": "punya", "has": "punya", "do": "lakukan", "does": "lakukan", "did": "lakukan",
    "go": "pergi", "come": "datang", "see": "lihat", "hear": "dengar", "speak": "bicara",
    "eat": "makan", "drink": "minum", "read": "baca", "write": "tulis", "learn": "belajar",
    "work": "kerja", "play": "bermain", "love": "cinta", "like": "suka", "want": "ingin",
    "need": "butuh", "help": "bantu", "give": "kasih", "take": "ambil", "make": "buat",
    "the": "", "a": "", "an": "", "and": "dan", "or": "atau", "but": "tapi",
    "this": "ini", "that": "itu", "these": "ini", "those": "itu",
    "today": "hari ini", "tomorrow": "besok", "yesterday": "kemarin",
    "morning": "pagi", "afternoon": "siang", "evening": "malam", "night": "malam",
    "food": "makanan", "water": "air", "book": "buku", "house": "rumah", "car": "mobil",
    "school": "sekolah", "office": "kantor", "city": "kota", "country": "negara",
    "man": "pria", "woman": "wanita", "child": "anak", "friend": "teman",
    "beautiful": "indah", "important": "penting", "interesting": "menarik",
    "language": "bahasa", "indonesian": "indonesia", "english": "inggris",
}

EN_SENTENCES = [
    "hello how are you today",
    "thank you very much for the help",
    "i want to learn the indonesian language",
    "good morning my friend",
    "please give me the book",
    "we go to the city tomorrow",
    "she is a beautiful woman",
    "the food is very good",
    "i love to read books at night",
    "they are happy with the new car",
    "do you want to eat food",
    "the child plays in the afternoon",
    "we work in the office today",
    "i need water please",
    "he speaks the english language well",
    "this is a very interesting book",
    "tomorrow is a new day",
    "sorry i was late",
    "yes i like this food",
    "no i do not want to go",
]

ID_TEMPLATES = [
    "halo bagaimana kamu hari ini",
    "terima kasih banyak untuk bantu",
    "saya ingin belajar bahasa indonesia",
    "selamat pagi teman saya",
    "tolong beri saya buku",
    "kami pergi ke kota besok",
    "dia adalah wanita indah",
    "makanan adalah sangat baik",
    "saya cinta untuk baca buku di malam",
    "mereka adalah senang dengan mobil baru",
    "apakah kamu ingin untuk makan makanan",
    "anak bermain di siang",
    "kami kerja di kantor hari ini",
    "saya butuh air tolong",
    "dia bicara bahasa inggris dengan baik",
    "ini adalah buku sangat menarik",
    "besok adalah hari baru",
    "maaf saya adalah terlambat",
    "ya saya suka makanan ini",
    "tidak saya tidak ingin untuk pergi",
]


def generate(n: int = 300, seed: int = SEED):
    rng = np.random.RandomState(seed)
    en_sentences = list(EN_SENTENCES)
    id_templates = list(ID_TEMPLATES)
    pairs = []
    for i in range(n):
        idx = i % len(en_sentences)
        en = en_sentences[idx]
        id_ = id_templates[idx]
        # shuffle word order slightly for variation
        en_words = en.split()
        rng.shuffle(en_words)
        pairs.append((" ".join(en_words), id_))
    return pairs


def load_data():
    return generate(n=300, seed=SEED)
