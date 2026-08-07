"""Demo: profanity filter."""
from src.pipeline import predict_texts


def main():
    samples = [
        "Hari ini cuaca cerah dan menyenangkan.",
        "Teks ini mengandung kata bangsat yang tidak sopan.",
        "Saya suka membaca buku di perpustakaan.",
        "Jangan gunakan anjing di tempat umum.",
    ]
    results = predict_texts(samples)
    for r in results:
        print(f"[{'CLEAN' if r['is_clean'] else 'PROFANE'}] {r['text']}")
        if r["found_words"]:
            print(f"  words: {r['found_words']}  sanitized: {r['sanitized']}")
    print("\nDEMO OK")


if __name__ == "__main__":
    main()
