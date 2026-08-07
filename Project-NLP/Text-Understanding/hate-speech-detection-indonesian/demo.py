"""Demo: classify Indonesian comments as hate / no_hate."""
from src.pipeline import predict


def main():
    samples = [
        "selamat pagi untuk semua yang berbahagia",
        "dasar babi kamu memang goblok",
        "berita tentang pendidikan sangat bermanfaat",
        "anjing banget sih orang kayak monyet",
        "mari kita diskusi bersama untuk topik yang baik",
    ]
    results = predict(samples)
    for r in results:
        print(f"[{r['label']} {r['confidence']}] {r['text_preview']}")
    print("\nDEMO OK")


if __name__ == "__main__":
    main()