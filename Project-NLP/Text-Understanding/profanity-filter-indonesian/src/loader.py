"""Synthetic data loader for Indonesian profanity filter."""
import numpy as np

SEED = 42

PROFANITY_WORDS = [
    "bangsat", "kontol", "memek", "ngentot", "goblok", "bego", "bodoh",
    "setan", "iblis", "anjing", "babi", "kafir", "sialan", "gila",
    "sampah", "bajingan", "asu", "bencong", "banci", "keparat",
]

CLEAN_TEMPLATES = [
    "Ini adalah teks yang sangat normal dan bersih.",
    "Hari ini cuaca cerah dan menyenangkan.",
    "Saya suka membaca buku di perpustakaan.",
    "Makanan Indonesia sangat beragam dan lezat.",
    "Pendidikan penting untuk masa depan bangsa.",
    "Teknologi membantu kehidupan menjadi lebih mudah.",
    "Musik adalah bahasa universal yang indah.",
    "Olahraga menjaga kesehatan tubuh kita.",
    "Keluarga adalah harta yang paling berharga.",
    "Kerja keras adalah kunci kesuksesan.",
    "Budaya Indonesia sangat kaya dan beragam.",
    "Lingkungan bersih menciptakan hidup sehat.",
    "Persatuan adalah kekuatan bangsa Indonesia.",
    "Ilmu pengetahuan membuka cakrawala baru.",
    "Saling membantu adalah perbuatan baik.",
]

PROFANE_TEMPLATES = [
    "Teks ini mengandung kata {} yang tidak sopan.",
    "Jangan gunakan {} di tempat umum.",
    "Kata {} sangat {} dan tidak pantas.",
    "Peringatan: {} ditemukan dalam konten ini.",
    "Menggunakan {} adalah tindakan yang sangat {}.",
]


def sanitize_text(text, found_words):
    result = text
    for word in found_words:
        result = result.replace(word, "*" * len(word))
    return result


def generate_texts(n=300):
    rng = np.random.RandomState(SEED)
    texts, labels, sanitized = [], [], []

    num_clean = n // 2
    num_profane = n - num_clean

    # Clean texts
    for i in range(num_clean):
        template = rng.choice(CLEAN_TEMPLATES)
        noise_words = ["sangat", "sekali", "benar-benar", "demikian"]
        if rng.random() < 0.3:
            noise = rng.choice(noise_words)
            words = template.split()
            pos = rng.integers(1, len(words))
            words.insert(pos, noise)
            template = " ".join(words)
        texts.append(template)
        labels.append(1)
        sanitized.append(template)

    # Profane texts
    for i in range(num_profane):
        profanity = rng.choice(PROFANITY_WORDS)
        template = rng.choice(PROFANE_TEMPLATES)
        modifiers = ["tidak sopan", "buruk", "kasar", "kejam", "sangat buruk", "parah"]
        modifier = rng.choice(modifiers) if "{}" in template and template.count("{}") == 2 else ""
        filler = rng.choice([""] * 3 + [profanity + " " + profanity])
        text = template.format(profanity, modifier) + f" {filler}".strip()
        texts.append(text)
        labels.append(0)
        sanitized.append(sanitize_text(text, [profanity]))

    return texts, labels, sanitized
