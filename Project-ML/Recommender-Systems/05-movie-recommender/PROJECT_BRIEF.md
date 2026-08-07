# 🏆 Sistem Rekomendasi Film — Project Brief

**Proyek:** Movie Recommender System  
**Author:** Fadil Iyad Rofid  
**Tanggal:** Agustus 2026  
**Dataset:** MovieLens 1M (1.000.209 rating, 3.900 film, 6.040 users)  
**Bahasa Dokumentasi:** Bahasa Indonesia  
**Bahasa Kode:** Python 3.11+

---

## 1. Gambaran Proyek (Project Overview)

Sistem Rekomendasi Film adalah aplikasi machine learning yang memberikan rekomendasi film yang dipersonalisasi kepada pengguna berdasarkan histori rating mereka. Proyek ini mengimplementasikan tiga pendekatan utama: **Collaborative Filtering** (SVD dari library Surprise), **Content-Based Filtering** (TF-IDF pada genre film), dan **Hybrid Recommender** (kombinasi berbobot dari kedua pendekatan).

Dataset yang digunakan adalah **MovieLens 1M** — standar industri dalam riset sistem rekomendasi yang dirilis oleh GroupLens Research, University of Minnesota. Dataset ini mencakup lebih dari 1 juta rating dari 6.040 pengguna pada 3.900 film, dengan rating berkisar 1–5.

Tujuan utama proyek ini adalah membangun pipeline ML end-to-end yang mencakup eksplorasi data, preprocessing, training model, evaluasi, dan deployment antarmuka web interaktif menggunakan Streamlit.

---

## 2. Pernyataan Masalah & Solusi

### Masalah (Problem Statement)

Di era streaming digital, pengguna menghadapi **information overload** — dengan ribuan film yang tersedia, menemukan konten yang relevan secara personal menjadi sulit dan memakan waktu. Platform seperti Netflix, Disney+, dan HBO Max menggunakan sistem rekomendasi untuk mengatasi masalah ini, namun algoritma mereka bersifat proprietary.

### Solusi (Solution)

Proyek ini membangun sistem rekomendasi film **open-source** yang dapat dipersonalisasi menggunakan pendekatan:

| Pendekatan | Penjelasan |
|---|---|
| **Collaborative Filtering (SVD)** | Menemukan pengguna dengan pola rating serupa, lalu merekomendasikan film yang disukai pengguna serupa namun belum ditonton |
| **Content-Based (TF-IDF)** | Menganalisis genre/fitur konten film, merekomendasikan film dengan profil genre mirip film yang telah disukai pengguna |
| **Hybrid Weighted Average** | Menggabungkan skor SVD dan TF-IDF dengan bobot konfigurasi untuk meningkatkan akurasi rekomendasi |

---

## 3. Tech Stack

```
┌─────────────────────────────────────────────────────┐
│                  STREAMLIT UI                       │
│              (Antarmuka Web Interaktif)              │
├─────────────────────────────────────────────────────┤
│                    app.py                            │
│         (Load model → API endpoints lokal)          │
├─────────────────────────────────────────────────────┤
│               PRE-TRAINED MODELS                     │
│     (SVD from Surprise  ·  TF-IDF Vectorizer)       │
├─────────────────────────────────────────────────────┤
│                 main.py (Training)                  │
│   (EDA → Preprocessing → SVD → TF-IDF → Hybrid)     │
├─────────────────────────────────────────────────────┤
│               CORE ML LIBRARIES                     │
│   pandas  scikit-learn  surprise  numpy  scipy      │
├─────────────────────────────────────────────────────┤
│               VISUALISASI & EVALUASI                │
│      matplotlib  seaborn  tabulate  joblib          │
├─────────────────────────────────────────────────────┤
│                 DATASET: MovieLens 1M               │
│    (movies.csv · ratings.csv · users.csv)            │
└─────────────────────────────────────────────────────┘
```

### Detail Library

| Library | Versi | Fungsi |
|---|---|---|
| `pandas` | ≥2.0 | Manipulasi data tabular, EDA |
| `numpy` | ≥1.24 | Komputasi numerik |
| `scikit-learn` | ≥1.3 | TF-IDF vectorizer, similarity metrics, preprocessing |
| `surprise` | ≥1.1 | SVD collaborative filtering, cross-validation |
| `streamlit` | ≥1.28 | Antarmuka web interaktif |
| `matplotlib` / `seaborn` | ≥3.7 | Visualisasi data dan metrik evaluasi |
| `joblib` | ≥1.3 | Serialisasi model pre-trained |
| `scikit-surprise` metadata | — | Dokumentasi dan tutorial SVD |

---

## 4. Fitur Proyek

### 4.1 Fitur Utama

- [ ] **User-Based Collaborative Filtering** — Rekomendasi berdasarkan rating pengguna serupa
- [ ] **Item-Based Collaborative Filtering (SVD)** — Dekomposisi matriks rating menggunakan SVD dari Surprise
- [ ] **Content-Based Filtering (TF-IDF)** — Rekomendasi berbasis kemiripan genre menggunakan TF-IDF dan cosine similarity
- [ ] **Hybrid Recommender** — Kombinasi berbobot: `score = α × SVD_score + (1-α) × content_score`
- [ ] **Top-K Recommendations** — Pengaturan K flexibel untuk menampilkan K film teratas
- [ ] **Cold Start Handling** — Strategi fallback untuk pengguna baru (popularity-based)
- [ ] **Model Serialization** — Save/load model pre-trained dengan joblib

### 4.2 Fitur Aplikasi Streamlit

- [ ] **Input User ID** — Masukkan user ID untuk mendapat rekomendasi personal
- [ ] **Slider K** — Atur jumlah rekomendasi (Top-10, Top-20, dst.)
- [ ] **Hybrid Weight Control** — Slider α untuk mengatur bobot SVD vs Content-Based
- [ ] **Movie Search** — Cari film dan lihat detail (genre, rata-rata rating)
- [ ] **Rating Statistics** — Distribusi rating dan statistik dataset
- [ ] **Evaluation Dashboard** — Tampilkan RMSE, MAE, Precision@K, Recall@K secara visual
- [ ] **Genre Filter** — Filter rekomendasi berdasarkan genre tertentu
- [ ] **Rating Prediction** — Prediksi rating untuk film tertentu oleh user tertentu

---

## 5. Struktur Proyek

```
05-movie-recommender/
│
├── PROJECT_BRIEF.md              ← Dokumentasi proyek ini
├── README.md                     ← README utama (badges, setup, usage)
├── requirements.txt              ← Daftar dependensi Python
├── .gitignore                    ← File yang diabaikan Git
│
├── data/
│   ├── raw/
│   │   ├── movies.csv            ← Data film (movieId, title, genres)
│   │   ├── ratings.csv           ← Data rating (userId, movieId, rating, timestamp)
│   │   └── users.csv             ← Data pengguna (userId, gender, age, occupation, zip)
│   └── processed/
│       ├── ratings_cleaned.csv   ← Rating setelah preprocessing
│       ├── movies_featured.csv   ← Film dengan fitur TF-IDF
│       └── train_test_split/     ← Split data training/testing
│
├── models/
│   ├── svd_model.pkl             ← Model SVD (Surprise)
│   ├── tfidf_vectorizer.pkl      ← TF-IDF vectorizer
│   ├── movie_features.pkl        ← Matriks fitur film (sparse)
│   ├── movie_index.pkl           ← Mapping movieId → index
│   └── hybrid_weights.json       ← Konfigurasi bobot hybrid
│
├── notebooks/
│   ├── 01_eda_movielens.ipynb     ← Eksplorasi data (visualisasi, insight)
│   ├── 02_preprocessing.ipynb    ← Data cleaning & feature engineering
│   ├── 03_svd_training.ipynb     ← Training SVD dengan cross-validation
│   ├── 04_content_based.ipynb     ← TF-IDF & cosine similarity
│   ├── 05_hybrid_model.ipynb      ← Kombinasi SVD + Content-Based
│   └── 06_evaluation.ipynb        ← Evaluasi metrik komprehensif
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py            ← Fungsi load & merge dataset MovieLens
│   ├── eda.py                    ← Analisis eksploratoris (statistik, plot)
│   ├── preprocessing.py          ← Data cleaning, encoding, train-test split
│   ├── collaborative_filtering.py # Training & evaluasi SVD (Surprise)
│   ├── content_based.py          ← TF-IDF + cosine similarity
│   ├── hybrid_recommender.py     ← Hybrid weighted average scorer
│   ├── evaluation.py             ← Hitung RMSE, MAE, Precision@K, Recall@K, NDCG
│   └── utils.py                  ← Helper functions (save/load model, dll)
│
├── main.py                       ← Script training pipeline end-to-end
├── app.py                        ← Streamlit web application
│
└── results/
    ├── metrics.csv               ← Tabel metrik evaluasi semua model
    ├── confusion_topk.json       ← Precision@K & Recall@K per-K
    ├── recommendation_examples.json # Contoh output rekomendasi
    └── plots/
        ├── rating_distribution.png
        ├── rmse_comparison.png
        ├── precision_recall_k.png
        └── genre_wordcloud.png
```

---

## 6. Rencana Implementasi 8 Langkah

### Fase 1 — Eksplorasi Data (EDA)
**Tujuan:** Memahami struktur dan karakteristik dataset MovieLens 1M.

**Aktivitas:**
1. Load `movies.csv`, `ratings.csv`, `users.csv` dengan pandas
2. Cek missing values, duplikat, outlier rating
3. Distribusi rating (histogram, boxplot)
4. Distribusi jumlah film per genre
5. Statistik rating per user dan per film
6. Analisis demografis: distribusi usia, gender, occupation
7. Identifikasi sparsity matrix rating
8. Generate insight dalam notebook `01_eda_movielens.ipynb`
9. Simpan plot ke `results/plots/`

**Deliverable:** Laporan EDA + visualisasi distribusi data.

---

### Fase 2 — Preprocessing & Feature Engineering
**Tujuan:** Bersihkan data dan siapkan fitur untuk modeling.

**Aktivitas:**
1. Hapus rating duplikat (user-movie pair duplikat)
2. Encode genre menjadi multi-hot encoding / TF-IDF input
3. Split data: 80% train, 20% test (stratified by userId)
4. Handle missing values (jika ada)
5. Normalisasi timestamp menjadi fitur temporal
6. Simpan `ratings_cleaned.csv` dan `movies_featured.csv`
7. Buat `user-movie` matrix (sparse) untuk analisis lanjutan
8. Identifikasi cold-start users (user dengan <5 rating) → strategi fallback

**Deliverable:** Dataset clean siap modeling, preprocessing pipeline.

---

### Fase 3 — Collaborative Filtering dengan SVD
**Tujuan:** Latih model SVD dari library Surprise untuk prediksi rating.

**Aktivitas:**
1. Setup Surprise library: `Dataset.load_from_df()` dengan kolom `[userId, movieId, rating]`
2. Define `SVD(n_factors=100, n_epochs=20, lr_all=0.005, reg_all=0.02)`
3. Cross-validation 5-fold untuk tuning hyperparameter
4. Grid search: `n_factors ∈ {50, 100, 150}`, `n_epochs ∈ {10, 20, 30}`, `lr ∈ {0.002, 0.005, 0.01}`
5. Training model final pada seluruh data train
6. Evaluasi: RMSE dan MAE pada test set
7. Serialisasi model: `svd_model.pkl` via joblib
8. Generate prediksi rating untuk seluruh user-movie pair di test set

**Deliverable:** `svd_model.pkl`, laporkan RMSE dan MAE terbaik.

---

### Fase 4 — Content-Based Filtering dengan TF-IDF
**Tujuan:** Rekomendasikan film berbasis kemiripan genre menggunakan TF-IDF.

**Aktivitas:**
1. Preprocess genre: lowercase, split dengan `|`, gabung jadi string per film
2. TF-IDF Vectorizer: `TfidfVectorizer(stop_words='english', max_features=500)`
3. Fit pada kolom genre seluruh film → sparse matrix fitur
4. Hitung cosine similarity: `sklearn.metrics.pairwise.cosine_similarity(movie_features)`
5. Buat movie index mapping: `movieId → array index`
6. Fungsi `get_content_recommendations(movie_id, top_k)` → K film paling mirip
7. Evaluasi content-based dengan Precision@K (jika ground truth tersedia)
8. Serialisasi: `tfidf_vectorizer.pkl`, `movie_features.pkl`, `movie_index.pkl`

**Deliverable:** Pipeline TF-IDF + cosine similarity, model tersimpan.

---

### Fase 5 — Hybrid Recommender
**Tujuan:** Gabungkan SVD score dan content score dengan bobot optimal.

**Aktivitas:**
1. Fungsi `get_svd_score(user_id, movie_id)` → rating prediksi SVD
2. Fungsi `get_content_score(movie_id)` → similarity score terhadap preferensi user
3. Bangun user preference profile: agregasi genre dari film yang di-rating tinggi (≥4)
4. Hybrid scoring formula:
   ```
   hybrid_score(user, movie) = α × norm_SVD(score) + (1-α) × norm_Content(score)
   ```
5. Tuning α dengan grid search: `α ∈ {0.0, 0.2, 0.4, 0.6, 0.8, 1.0}`
6. Evaluasi setiap kombinasi α dengan RMSE dan Precision@K
7. Pilih α optimal berdasarkan kombinasi RMSE + Precision@K
8. Simpan `hybrid_weights.json` dengan konfigurasi terbaik

**Deliverable:** Model hybrid dengan α optimal, threshold tuning.

---

### Fase 6 — Evaluasi Komprehensif
**Tujuan:** Ukur performa semua model dengan metrik standar.

**Aktivitas:**
1. Hitung **RMSE** (Root Mean Square Error):
   ```
   RMSE = √(Σ(predicted - actual)² / N)
   ```
2. Hitung **MAE** (Mean Absolute Error):
   ```
   MAE = Σ|predicted - actual| / N
   ```
3. Hitung **Precision@K** — proporsi item relevan di Top-K:
   ```
   Precision@K = (# recommended items that are relevant) / K
   ```
4. Hitung **Recall@K** — proporsi item relevan yang direkomendasikan:
   ```
   Recall@K = (# recommended items that are relevant) / (# total relevant items)
   ```
5. Hitung **NDCG@K** (Normalized Discounted Cumulative Gain):
   ```
   NDCG@K = DCG@K / IDCG@K
   ```
6. Plot: Precision-Recall curve, RMSE comparison bar chart
7. Bandingkan SVD vs Content-Based vs Hybrid
8. Simpan semua metrik ke `results/metrics.csv` dan `results/confusion_topk.json`

**Deliverable:** Laporan evaluasi lengkap, perbandingan antar model.

---

### Fase 7 — Streamlit Demo Development
**Tujuan:** Bangun antarmuka web interaktif untuk demonstrasi sistem rekomendasi.

**Aktivitas:**
1. Setup `app.py` dengan Streamlit
2. Halaman utama: header, deskripsi proyek, sidebar navigation
3. **Tab 1 — Rekomendasi:** Input user ID → K slider → hybrid α slider → tampilkan Top-K film
4. **Tab 2 — Prediksi Rating:** Input user ID + movie title → tampilkan rating prediksi
5. **Tab 3 — Eksplorasi Data:** Tampilkan distribusi rating, top film, genre stats
6. **Tab 4 — Evaluasi:** Plot RMSE/MAE comparison, Precision@K & Recall@K curves
7. **Tab 5 — Movie Search:** Cari film, lihat genre, rating rata-rata, film serupa
8. Load pre-trained models di awal (cache Streamlit)
9. Styling: custom CSS, tema gelap, visualisasi yang informatif

**Deliverable:** `app.py` yang dapat di-run dengan `streamlit run app.py`.

---

### Fase 8 — Deployment & Finalisasi
**Tujuan:** Finalisasi proyek untuk portfolio (local deployment + dokumentasi).

**Aktivitas:**
1. Buat `requirements.txt` lengkap dengan versi pinning
2. Buat `.gitignore` yang tepat (exclude `__pycache__`, `.pkl` besar, data raw)
3. Tulis `README.md` profesional dengan badges, screenshot, instruksi
4. Buat `Dockerfile` (opsional) untuk containerisasi
5. Buat script `run.sh` / `run.bat` untuk kemudahan running
6. Validasi seluruh pipeline: `python main.py` → training selesai tanpa error
7. Test `streamlit run app.py` → semua tab berfungsi
8. Buat presentasi ringkasan (slide deck) untuk portfolio
9. Push ke GitHub dengan commit history yang rapih

**Deliverable:** Repository siap deploy, README lengkap, dokumentasi portfolio-quality.

---

## 7. Template README.md

```markdown
# 🎬 Movie Recommender System

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Dataset](https://img.shields.io/badge/Dataset-MovieLens%201M-orange.svg)
![ML](https://img.shields.io/badge/ML-SVD%20%2B%20TF--IDF-red.svg)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red.svg)

> Sistem rekomendasi film personalisasi menggunakan Collaborative Filtering (SVD), Content-Based Filtering (TF-IDF), dan Hybrid Recommender. Dibangun dengan Python 3.11+, Streamlit, dan dataset MovieLens 1M.

## 📌 Fitur Utama

| Fitur | Deskripsi |
|---|---|
| **SVD Collaborative Filtering** | Dekomposisi matriks rating dengan Surprise SVD |
| **Content-Based (TF-IDF)** | Rekomendasi berbasis kemiripan genre film |
| **Hybrid Recommender** | Kombinasi berbobot SVD + Content-Based |
| **Top-K Recommendations** | K film teratas yang dipersonalisasi |
| **Cold Start Handling** | Fallback popularity-based untuk user baru |
| **Evaluasi Komprehensif** | RMSE, MAE, Precision@K, Recall@K, NDCG |

## 🛠️ Tech Stack

```
pandas  ·  scikit-learn  ·  surprise  ·  Streamlit
numpy  ·  matplotlib  ·  seaborn  ·  joblib
```

## 🚀 Instalasi

```bash
# 1. Clone repository
git clone https://github.com/fadiliyadr/movie-recommender.git
cd movie-recommender

# 2. Buat virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# 3. Install dependensi
pip install -r requirements.txt

# 4. Download dataset MovieLens 1M
# Letakkan di folder data/raw/:
#   - movies.csv
#   - ratings.csv
#   - users.csv
```

## 📖 Cara Penggunaan

```bash
# Training model (pipeline end-to-end)
python main.py

# Jalankan Streamlit app
streamlit run app.py
```

Buka `http://localhost:8501` di browser Anda.

## 📂 Struktur Proyek

```
05-movie-recommender/
├── data/raw/           # Dataset MovieLens 1M
├── models/             # Model pre-trained (.pkl)
├── notebooks/          # Jupyter notebooks (EDA, training, evaluation)
├── src/                # Source code modular
│   ├── data_loader.py
│   ├── collaborative_filtering.py
│   ├── content_based.py
│   ├── hybrid_recommender.py
│   └── evaluation.py
├── main.py             # Training pipeline
├── app.py              # Streamlit web app
└── results/            # Output evaluasi & plot
```

## 📊 Hasil Evaluasi

| Model | RMSE | MAE | Precision@10 | Recall@10 | NDCG@10 |
|---|---|---|---|---|---|
| SVD (Surprise) | TBD | TBD | TBD | TBD | TBD |
| Content-Based (TF-IDF) | TBD | TBD | TBD | TBD | TBD |
| Hybrid (α=TBD) | TBD | TBD | TBD | TBD | TBD |

> ⚠️ Nilai metrik akan diisi setelah training selesai (`python main.py`).

## 🎥 Demo

```
[PLACEHOLDER: GIF demo aplikasi Streamlit di sini]
```

## 🔮 Next Steps & Roadmap

- [ ] Implementasi Neural Collaborative Filtering (NCF) dengan PyTorch
- [ ] Integrasi API TMDB untuk poster film dan metadata tambahan
- [ ] Deployment ke Streamlit Cloud / Hugging Face Spaces
- [ ] A/B testing untuk tuning bobot hybrid
- [ ] Implementasi Matrix Factorization alternatif (NMF, SVD++)
- [ ] Real-time model retraining pipeline
- [ ] Personalisasi halaman landing berdasarkan preferensi genre

## 🙏 Acknowledgments

- **GroupLens Research** — Dataset MovieLens 1M
- **Nicolas Hug** — Library Surprise
- **Streamlit** — Framework web application
- **Fadil Iyad Rofid** — Developer & Author

---

⭐ Star repository ini jika bermanfaat!
```

---

## 8. requirements.txt

```
# Core Data Science
pandas>=2.0.0
numpy>=1.24.0
scipy>=1.10.0

# Machine Learning
scikit-learn>=1.3.0
scikit-surprise>=1.1.3

# Web Application
streamlit>=1.28.0

# Visualization
matplotlib>=3.7.0
seaborn>=0.12.0

# Serialization & Utilities
joblib>=1.3.0
python-dotenv>=1.0.0

# Jupyter & Dev Tools
jupyter>=1.0.0
ipykernel>=6.25.0
```

---

## 9. .gitignore

```
# Byte-compiled / optimized / DLL files
__pycache__/
*.py[cod]
*$py.class
*.so

# Virtual environment
venv/
env/
.venv/
ENV/
env/

# Distribution / packaging
dist/
build/
*.egg-info/
*.egg

# Jupyter Notebook
.ipynb_checkpoints/
*.ipynb

# Model artifacts (optional — uncomment if models are large)
# models/*.pkl
# models/*.joblib

# Data files
data/raw/
data/processed/*.csv

# Results
results/plots/*.png
results/*.csv
results/*.json

# IDE
.vscode/
.idea/
*.swp
*.swo
*~

# OS
.DS_Store
Thumbs.db

# Environment variables
.env
.env.local

# Logs
*.log
logs/

# Temporary files
tmp/
temp/
*.tmp
```

---

## 10. Skeleton main.py (Training Pipeline)

```python
"""
main.py — Movie Recommender System Training Pipeline
Author: Fadil Iyad Rofid
Dataset: MovieLens 1M

Pipeline End-to-End:
  1. Load & merge data
  2. EDA & preprocessing
  3. Train SVD (Surprise)
  4. Train Content-Based (TF-IDF)
  5. Build Hybrid Recommender
  6. Evaluate & save results
"""

import os
import json
import warnings
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────
DATA_DIR = Path("data/raw")
MODEL_DIR = Path("models")
RESULTS_DIR = Path("results")
NOTEBOOK_DIR = Path("notebooks")

SVD_PARAMS = {
    "n_factors": 100,
    "n_epochs": 20,
    "lr_all": 0.005,
    "reg_all": 0.02,
}
HYBRID_ALPHA = 0.7  # Weight for SVD score (1-alpha = content weight)
TOP_K = 10
RANDOM_STATE = 42


def main():
    """Pipeline utama training sistem rekomendasi film."""
    logger.info("=" * 60)
    logger.info("MOVIE RECOMMENDER — TRAINING PIPELINE")
    logger.info("=" * 60)

    # ── Step 1: Load Data ──────────────────────────────────────
    logger.info("[1/8] Memuat dataset MovieLens 1M...")
    # from src.data_loader import load_movielens
    # ratings, movies, users = load_movielens(DATA_DIR)
    # logger.info(f"  Ratings : {len(ratings):,} records")
    # logger.info(f"  Movies  : {len(movies):,} films")
    # logger.info(f"  Users   : {len(users):,} users")
    raise NotImplementedError("Implementasi di sini")

    # ── Step 2: EDA ─────────────────────────────────────────────
    logger.info("[2/8] Analisis Eksploratoris (EDA)...")
    # from src.eda import run_eda
    # run_eda(ratings, movies, users, RESULTS_DIR)
    raise NotImplementedError("Implementasi di sini")

    # ── Step 3: Preprocessing ───────────────────────────────────
    logger.info("[3/8] Preprocessing data...")
    # from src.preprocessing import preprocess_data
    # ratings_clean, movies_feat = preprocess_data(ratings, movies)
    # train_df, test_df = train_test_split(ratings_clean, test_size=0.2)
    raise NotImplementedError("Implementasi di sini")

    # ── Step 4: Collaborative Filtering (SVD) ──────────────────
    logger.info("[4/8] Training SVD (Collaborative Filtering)...")
    # from src.collaborative_filtering import train_svd, evaluate_svd
    # svd_model = train_svd(train_df, params=SVD_PARAMS)
    # svd_metrics = evaluate_svd(svd_model, test_df)
    # logger.info(f"  SVD RMSE: {svd_metrics['rmse']:.4f}")
    # logger.info(f"  SVD MAE : {svd_metrics['mae']:.4f}")
    # joblib.dump(svd_model, MODEL_DIR / "svd_model.pkl")
    raise NotImplementedError("Implementasi di sini")

    # ── Step 5: Content-Based (TF-IDF) ──────────────────────────
    logger.info("[5/8] Training Content-Based (TF-IDF)...")
    # from src.content_based import train_content_based
    # tfidf_vec, movie_features, movie_index = train_content_based(movies_feat)
    # joblib.dump(tfidf_vec, MODEL_DIR / "tfidf_vectorizer.pkl")
    # joblib.dump(movie_features, MODEL_DIR / "movie_features.pkl")
    # joblib.dump(movie_index, MODEL_DIR / "movie_index.pkl")
    raise NotImplementedError("Implementasi di sini")

    # ── Step 6: Hybrid Recommender ───────────────────────────────
    logger.info("[6/8] Membangun Hybrid Recommender...")
    # from src.hybrid_recommender import build_hybrid
    # hybrid_config = build_hybrid(
    #     svd_model, tfidf_vec, movie_features, movie_index,
    #     alpha=HYBRID_ALPHA, train_df=train_df
    # )
    # joblib.dump(hybrid_config, MODEL_DIR / "hybrid_config.pkl")
    raise NotImplementedError("Implementasi di sini")

    # ── Step 7: Evaluation ─────────────────────────────────────
    logger.info("[7/8] Evaluasi komprehensif model...")
    # from src.evaluation import evaluate_all
    # results = evaluate_all(
    #     svd_model, hybrid_config, test_df,
    #     movies_feat, movie_features,
    #     top_k_list=[5, 10, 20, 50]
    # )
    # Save results
    # (RESULTS_DIR / "metrics.csv").parent.mkdir(parents=True, exist_ok=True)
    # pd.DataFrame([results["metrics"]]).to_csv(RESULTS_DIR / "metrics.csv", index=False)
    # with open(RESULTS_DIR / "confusion_topk.json", "w") as f:
    #     json.dump(results["topk"], f, indent=2)
    raise NotImplementedError("Implementasi di sini")

    # ── Step 8: Finalisasi ──────────────────────────────────────
    logger.info("[8/8] Menyimpan konfigurasi akhir...")
    # config = {
    #     "svd_params": SVD_PARAMS,
    #     "hybrid_alpha": HYBRID_ALPHA,
    #     "top_k": TOP_K,
    #     "random_state": RANDOM_STATE,
    #     "results": str(RESULTS_DIR / "metrics.csv"),
    # }
    # with open(MODEL_DIR / "config.json", "w") as f:
    #     json.dump(config, f, indent=2)
    logger.info("=" * 60)
    logger.info("PIPELINE SELESAI ✓")
    logger.info(f"Model tersimpan di: {MODEL_DIR}")
    logger.info(f"Hasil evaluasi di: {RESULTS_DIR}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
```

---

## 11. Skeleton app.py (Streamlit Application)

```python
"""
app.py — Movie Recommender System Streamlit App
Author: Fadil Iyad Rofid
Dataset: MovieLens 1M

Fitur:
  - Rekomendasi Top-K personalisasi
  - Prediksi rating untuk user-film tertentu
  - Eksplorasi data (distribusi, statistik)
  - Evaluasi model (RMSE, Precision@K, Recall@K)
  - Pencarian film & film serupa
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# ─────────────────────────────────────────────────────────────
# Page Configuration
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS — Tema gelap profesional
st.markdown("""
<style>
    .stApp { background-color: #0e1117; color: #fafafa; }
    .reportview-container .main .block-container {
        padding-top: 2rem; padding-bottom: 2rem;
    }
    h1, h2, h3 { color: #00d4ff; }
    .metric-card {
        background: #161b22; border-radius: 8px; padding: 1rem;
        border: 1px solid #30363d; text-align: center;
    }
    .stDataFrame { background: #161b22; }
    div[data-testid="stExpander"] { background: #161b22; }
    .streamlit-expanderHeader { color: #fafafa; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# Load Models (Cache)
# ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    """Load semua model pre-trained dari folder models/."""
    model_dir = Path("models")
    models = {}
    try:
        models["svd"] = joblib.load(model_dir / "svd_model.pkl")
        models["tfidf"] = joblib.load(model_dir / "tfidf_vectorizer.pkl")
        models["movie_features"] = joblib.load(model_dir / "movie_features.pkl")
        models["movie_index"] = joblib.load(model_dir / "movie_index.pkl")
        models["hybrid_config"] = joblib.load(model_dir / "hybrid_config.pkl")
        return models, None
    except FileNotFoundError as e:
        return None, str(e)

@st.cache_data
def load_data():
    """Load dataset untuk display."""
    data_dir = Path("data/raw")
    try:
        movies = pd.read_csv(data_dir / "movies.csv")
        ratings = pd.read_csv(data_dir / "ratings.csv")
        return movies, ratings, None
    except FileNotFoundError as e:
        return None, None, str(e)

# ─────────────────────────────────────────────────────────────
# Sidebar Navigation
# ─────────────────────────────────────────────────────────────
st.sidebar.title("🎬 Movie Recommender")
st.sidebar.markdown("**Author:** Fadil Iyad Rofid")
st.sidebar.markdown("---")

pages = {
    "🏠 Beranda": "home",
    "🎯 Rekomendasi": "recommend",
    "⭐ Prediksi Rating": "predict",
    "📊 Eksplorasi Data": "eda",
    "📈 Evaluasi Model": "evaluation",
    "🔍 Pencarian Film": "search",
}
selected = st.sidebar.radio("Navigasi", list(pages.keys()))
st.session_state["page"] = pages[selected]

# ─────────────────────────────────────────────────────────────
# Tab: Home
# ─────────────────────────────────────────────────────────────
if st.session_state["page"] == "home":
    st.title("🎬 Sistem Rekomendasi Film")
    st.markdown("---")
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        Selamat datang di **Sistem Rekomendasi Film** — aplikasi machine learning
        yang memberikan rekomendasi film yang dipersonalisasi untuk Anda.

        ### Pendekatan yang Digunakan

        | Pendekatan | Algoritma | Penjelasan |
        |---|---|---|
        | **Collaborative Filtering** | SVD (Surprise) | Menemukan pola rating antar pengguna |
        | **Content-Based** | TF-IDF + Cosine Similarity | Menganalisis kemiripan genre film |
        | **Hybrid** | Weighted Average | Kombinasi optimal kedua pendekatan |

        ### Tech Stack
        - `Python 3.11+` · `pandas` · `scikit-learn` · `surprise`
        - `Streamlit` · `matplotlib` · `seaborn`
        - Dataset: **MovieLens 1M** (1M+ ratings, 6K+ users, 3.9K films)
        """)
    with col2:
        st.image("https://via.placeholder.com/300x200/161b22/00d4ff?text=Movie+Recommender",
                 caption="Movie Recommender System")

    st.sidebar.markdown("---")
    st.sidebar.info("📌 Jalankan `python main.py` terlebih dahulu untuk training model.")

# ─────────────────────────────────────────────────────────────
# Tab: Rekomendasi
# ─────────────────────────────────────────────────────────────
elif st.session_state["page"] == "recommend":
    st.title("🎯 Rekomendasi Film Personalisasi")
    st.markdown("Masukkan **User ID** untuk mendapatkan rekomendasi film yang dipersonalisasi.")

    models_loaded, load_error = load_models()
    movies, ratings, data_error = load_data()

    if load_error or data_error:
        st.error(f"⚠️ Gagal memuat model/data: {load_error or data_error}")
        st.info("💡 Pastikan Anda sudah menjalankan `python main.py` terlebih dahulu.")
    else:
        col_user, col_k, col_alpha = st.columns([1, 1, 1])
        with col_user:
            user_id = st.number_input("User ID", min_value=1, max_value=6040, value=1, step=1)
        with col_k:
            top_k = st.slider("Jumlah Rekomendasi (K)", 5, 50, 10)
        with col_alpha:
            alpha = st.slider("Bobot Hybrid (α)", 0.0, 1.0, 0.7, 0.05,
                               help="α=1.0 → SVD only, α=0.0 → Content-Based only")

        if st.button("🔮 Dapatkan Rekomendasi", type="primary", use_container_width=True):
            with st.spinner("Menghitung rekomendasi..."):
                # Placeholder: implementasi hybrid recommendation di sini
                # from src.hybrid_recommender import get_recommendations
                # recommendations = get_recommendations(
                #     user_id, models_loaded, movies,
                #     top_k=top_k, alpha=alpha
                # )
                st.info("🎬 Rekomendasi untuk user ini akan muncul di sini setelah model di-train.")

                # Display sample results (dummy)
                sample_recs = pd.DataFrame({
                    "Rank": [1, 2, 3, 4, 5],
                    "Film": ["Film A", "Film B", "Film C", "Film D", "Film E"],
                    "Genre": ["Action, Drama", "Comedy, Romance", "Sci-Fi, Thriller",
                              "Animation, Family", "Horror, Mystery"],
                    "Hybrid Score": [0.95, 0.89, 0.84, 0.81, 0.78],
                    "SVD Score": [4.2, 4.1, 4.0, 3.9, 3.8],
                    "Content Score": [0.91, 0.87, 0.82, 0.80, 0.76],
                })
                st.dataframe(sample_recs, use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────────────────────
# Tab: Prediksi Rating
# ─────────────────────────────────────────────────────────────
elif st.session_state["page"] == "predict":
    st.title("⭐ Prediksi Rating")
    st.markdown("Prediksi rating yang akan diberikan pengguna pada film tertentu.")

    col_uid, col_movie = st.columns([1, 2])
    with col_uid:
        uid = st.number_input("User ID", min_value=1, max_value=6040, value=1)
    with col_movie:
        movie_title = st.text_input("Judul Film", placeholder="Contoh: Toy Story (1995)")

    if st.button("🔍 Prediksi Rating"):
        st.info("📌 Rating prediksi akan muncul di sini setelah model di-train.")
        # Placeholder: implementasi prediksi SVD di sini
        # st.metric("Rating Prediksi", f"{predicted_rating:.2f} / 5.0")

# ─────────────────────────────────────────────────────────────
# Tab: EDA
# ─────────────────────────────────────────────────────────────
elif st.session_state["page"] == "eda":
    st.title("📊 Eksplorasi Data MovieLens 1M")

    movies, ratings, data_error = load_data()
    if data_error:
        st.error(f"⚠️ {data_error}")
    else:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Rating", f"{len(ratings):,}")
        col2.metric("Total Film", f"{len(movies):,}")
        col3.metric("Total User", f"{ratings['userId'].nunique():,}")
        col4.metric("Rating Rata-rata", f"{ratings['rating'].mean():.2f}")

        st.markdown("---")
        tab_dist, tab_genre, tab_popular = st.tabs(
            ["📈 Distribusi Rating", "🎭 Statistik Genre", "🏆 Film Populer"]
        )

        with tab_dist:
            st.subheader("Distribusi Rating")
            if "rating_distribution.png" in os.listdir(RESULTS_DIR / "plots"):
                st.image(RESULTS_DIR / "plots" / "rating_distribution.png")
            else:
                hist_data = ratings["rating"].value_counts().sort_index()
                st.bar_chart(hist_data)

        with tab_genre:
            st.subheader("Genre Film")
            # Placeholder: plot genre distribution
            st.info("📊 Plot distribusi genre tersedia setelah EDA selesai.")

        with tab_popular:
            st.subheader("Film dengan Rating Tertinggi")
            top_movies = (ratings.groupby("movieId")["rating"]
                          .agg(["mean", "count"])
                          .query("count >= 100")
                          .sort_values("mean", ascending=False)
                          .head(20))
            top_movies.columns = ["Rating Rata-rata", "Jumlah Rating"]
            st.dataframe(top_movies, use_container_width=True)

# ─────────────────────────────────────────────────────────────
# Tab: Evaluasi
# ─────────────────────────────────────────────────────────────
elif st.session_state["page"] == "evaluation":
    st.title("📈 Evaluasi Model")

    st.markdown("""
    ### Metrik Evaluasi yang Digunakan

    | Metrik | Formula | Penjelasan |
    |---|---|---|
    | **RMSE** | `√(Σ(pred-actual)²/N)` | Akurasi prediksi rating (lebih kecil lebih baik) |
    | **MAE** | `Σ\|pred-actual\|/N` | Error absolut rata-rata (lebih kecil lebih baik) |
    | **Precision@K** | `relevant∩recommended / K` | Ketepatan rekomendasi Top-K |
    | **Recall@K** | `relevant∩recommended / total_relevant` | Kelengkapan rekomendasi |
    | **NDCG@K** | `DCG/IDCG` | Gain kumulatif ter-discount yang dinormalisasi |
    """)

    # Placeholder: load and display evaluation results
    try:
        metrics_df = pd.read_csv(RESULTS_DIR / "metrics.csv")
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)
    except FileNotFoundError:
        st.info("📌 Hasil evaluasi akan tersedia setelah `python main.py` dijalankan.")

    col_rmse, col_mae = st.columns(2)
    with col_rmse:
        st.metric("SVD RMSE", "TBD", delta_color="normal")
    with col_mae:
        st.metric("SVD MAE", "TBD", delta_color="normal")

# ─────────────────────────────────────────────────────────────
# Tab: Pencarian Film
# ─────────────────────────────────────────────────────────────
elif st.session_state["page"] == "search":
    st.title("🔍 Pencarian Film")
    st.markdown("Cari film dan temukan film-film serupa berdasarkan genre.")

    movies, _, data_error = load_data()
    if data_error:
        st.error(f"⚠️ {data_error}")
    else:
        search_query = st.text_input("Cari judul film...", placeholder="Ketik judul film...")
        if search_query:
            results = movies[movies["title"].str.contains(search_query, case=False, na=False)]
            st.dataframe(results, use_container_width=True, hide_index=True)
            st.info(f"Ditemukan {len(results)} film.")
        else:
            st.dataframe(movies.head(10), use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.caption("© 2026 · Fadil Iyad Rofid · Movie Recommender System")
```

---

## 12. Metrik Evaluasi

### 12.1 RMSE (Root Mean Square Error)

```python
def rmse(y_true, y_pred):
    """Root Mean Square Error — mengukur akurasi prediksi rating."""
    return np.sqrt(np.mean((np.array(y_true) - np.array(y_pred)) ** 2))
```

**Interpretasi:** Nilai RMSE menunjukkan rata-rata deviasi kuadrat antara rating prediksi dan aktual. Semakin kecil nilainya, semakin akurat model. Untuk rating 1–5, RMSE < 0.9 dianggap baik, RMSE < 0.8 dianggap sangat baik.

---

### 12.2 MAE (Mean Absolute Error)

```python
def mae(y_true, y_pred):
    """Mean Absolute Error — rata-rata error absolut."""
    return np.mean(np.abs(np.array(y_true) - np.array(y_pred)))
```

**Interpretasi:** MAE lebih robust terhadap outlier dibanding RMSE karena tidak mengkuadratkan error. MAE < 0.7 dianggap baik untuk skala rating 1–5.

---

### 12.3 Precision@K

```python
def precision_at_k(relevant_items, recommended_items, k):
    """
    Precision@K — proporsi item relevan di dalam Top-K rekomendasi.

    Formula:
        Precision@K = |relevant_items ∩ recommended_items[:K]| / K

    Args:
        relevant_items: set/list of truly relevant items for user
        recommended_items: ordered list of recommended items (ranked)
        k: jumlah rekomendasi teratas yang dipertimbangkan

    Returns:
        float: Nilai Precision@K antara 0 dan 1
    """
    recommended_k = set(recommended_items[:k])
    relevant_set = set(relevant_items)
    num_relevant_and_recommended = len(relevant_set & recommended_k)
    return num_relevant_and_recommended / k if k > 0 else 0.0
```

**Interpretasi:** Precision@K = 0.8 berarti 80% dari K film yang direkomendasikan memang relevan bagi pengguna. Berguna ketika biaya rekomendasi yang tidak relevan tinggi (misalnya, user subscription).

---

### 12.4 Recall@K

```python
def recall_at_k(relevant_items, recommended_items, k):
    """
    Recall@K — proporsi item relevan yang berhasil direkomendasikan.

    Formula:
        Recall@K = |relevant_items ∩ recommended_items[:K]| / |relevant_items|

    Args:
        relevant_items: set/list of truly relevant items for user
        recommended_items: ordered list of recommended items (ranked)
        k: jumlah rekomendasi teratas

    Returns:
        float: Nilai Recall@K antara 0 dan 1
    """
    recommended_k = set(recommended_items[:k])
    relevant_set = set(relevant_items)
    if len(relevant_set) == 0:
        return 0.0
    num_relevant_and_recommended = len(relevant_set & recommended_k)
    return num_relevant_and_recommended / len(relevant_set)
```

**Interpretasi:** Recall@K mengukur seberapa lengkap rekomendasi kita. Recall@K = 0.6 berarti model berhasil merekomendasikan 60% dari semua item yang seharusnya relevan. Berguna ketika biaya kehilangan rekomendasi relevan tinggi.

---

### 12.5 NDCG@K (Normalized Discounted Cumulative Gain)

```python
def dcg_at_k(gains, k):
    """DCG@K — Discounted Cumulative Gain."""
    gains = np.asarray(gains)[:k]
    if len(gains) == 0:
        return 0.0
    # Log2(i+1) discount: posisi lebih tinggi = discount lebih kecil
    discounts = np.log2(np.arange(2, len(gains) + 2))
    return np.sum(gains / discounts)

def ndcg_at_k(relevant_items, recommended_items, k, relevance_scores=None):
    """
    NDCG@K — Normalized Discounted Cumulative Gain.
    Mengukur kualitas ranking rekomendasi dengan mempertimbangkan posisi.

    Formula:
        NDCG@K = DCG@K / IDCG@K

    di mana:
        DCG@K = Σ (rel_i / log2(i+1)) untuk i=1..K
        IDCG@K = DCG@K untuk ranking sempurna (ideal order)

    Returns:
        float: NDCG@K antara 0 dan 1 (1 = ranking sempurna)
    """
    if relevance_scores is None:
        # Binary relevance: 1 jika relevan, 0 jika tidak
        gains = [1.0 if item in set(relevant_items) else 0.0
                 for item in recommended_items[:k]]
    else:
        gains = [relevance_scores.get(item, 0.0) for item in recommended_items[:k]]

    dcg = dcg_at_k(gains, k)
    ideal_gains = sorted(gains, reverse=True)
    idcg = dcg_at_k(ideal_gains, k)
    return dcg / idcg if idcg > 0 else 0.0
```

**Interpretasi:** NDCG@K = 1.0 berarti rekomendasi berada dalam urutan ranking sempurna (film paling relevan di posisi teratas). NDCG sangat penting karena posisi film dalam ranking memengaruhi user experience secara eksponensial.

---

## 13. Next Steps & Roadmap Pengembangan

Berikut rencana pengembangan lanjutan untuk meningkatkan kapabilitas sistem rekomendasi:

### Fase Lanjutan (Setelah MVP)

| # | Langkah | Deskripsi | Estimasi Effort |
|---|---|---|---|
| 1 | **Neural Collaborative Filtering (NCF)** | Implementasi model NCF dengan PyTorch — menggantikan SVD linier dengan neural network untuk menangkap pola non-linear user-item interaction | ⭐⭐⭐ |
| 2 | **Integrasi TMDB API** | Ambil poster film, sinopsis, cast, dan metadata tambahan dari TMDB untuk memperkaya tampilan rekomendasi | ⭐⭐ |
| 3 | **Deployment ke Streamlit Cloud** | Deploy aplikasi Streamlit ke Streamlit Cloud / Hugging Face Spaces agar dapat diakses publik tanpa instalasi lokal | ⭐ |
| 4 | **A/B Testing Pipeline** | Bangun sistem A/B testing untuk membandingkan performa SVD vs Hybrid vs NCF secara live dengan real user feedback | ⭐⭐⭐ |
| 5 | **Matrix Factorization Alternatif** | Eksplorasi NMF, SVD++, dan Implicit ALS untuk perbandingan metode faktorisasi matriks | ⭐⭐ |
| 6 | **Real-Time Retraining** | Bangun pipeline CI/CD untuk retraining model secara berkala (weekly/monthly) dengan data rating terbaru | ⭐⭐⭐ |
| 7 | **Personalisasi Landing Page** | halaman utama Streamlit yang adaptif berdasarkan preferensi genre yang dipelajari dari histori pengguna | ⭐⭐ |
| 8 | **Context-Aware Recommending** | Pertimbangkan faktor kontekstual (waktu, mood, season) menggunakan Contextual Bandits | ⭐⭐⭐⭐ |
| 9 | **Explainability** | Tambahkan explanation pada setiap rekomendasi (misalnya: "Direkomendasikan karena Anda suka genre Action dan film serupa dengan film X") | ⭐⭐ |
| 10 | **Scalability Optimization** | Optimasi untuk dataset lebih besar (MovieLens 20M atau 25M) dengan teknik sampling dan approximate nearest neighbors (FAISS/Annoy) | ⭐⭐⭐ |

### Pertimbangan Ekspansi Model

```
┌──────────────────────────────────────────────────────────────┐
│                    RECOMMENDER EVOLUTION                      │
│                                                               │
│  MVP (Proyek ini)                                             │
│  ├── SVD (Linear Matrix Factorization)                       │
│  ├── TF-IDF + Cosine Similarity                             │
│  └── Hybrid Weighted Average                                 │
│       ↓                                                       │
│  V2 (Next Steps)                                              │
│  ├── Neural Collaborative Filtering (NCF)                    │
│  ├── Deep Content Features (genre embeddings)                │
│  └── Graph-Based (Graph Neural Networks)                     │
│       ↓                                                       │
│  V3 (Advanced)                                                 │
│  ├── Large Language Model for explanations                   │
│  ├── Reinforcement Learning for recommendation strategy      │
│  └── Federated Learning (privacy-preserving)                 │
└──────────────────────────────────────────────────────────────┘
```

---

## 14. Catatan Teknis Penting

### Handling Cold Start Problem

```python
def handle_cold_start(user_id, ratings_df, movies_df, top_k=10):
    """
    Strategi fallback untuk pengguna baru (cold start user).
    cold_start_user: user dengan <5 rating dalam data training.
    """
    cold_start_threshold = 5
    user_rating_count = ratings_df[ratings_df["userId"] == user_id].shape[0]

    if user_rating_count < cold_start_threshold:
        # Fallback: popularity-based recommendation
        popular_movies = (
            ratings_df.groupby("movieId")["rating"]
            .agg(["mean", "count"])
            .query(f"count >= 50")
            .sort_values("mean", ascending=False)
            .head(top_k)
            .index
        )
        return movies_df[movies_df["movieId"].isin(popular_movies)]["title"].tolist()
    else:
        raise ValueError("User bukan cold-start — gunakan model utama.")
```

### Optimalisasi TF-IDF untuk Genre

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def build_genre_features(movies_df):
    """
    Mengubah genre multi-label menjadi fitur TF-IDF.
    Setiap film bisa memiliki beberapa genre (dipisah oleh '|').
    """
    # Gabungkan genre dengan spasi agar TF-IDF memperlakukan
    # setiap genre sebagai token individual
    movies_df = movies_df.copy()
    movies_df["genres_processed"] = (
        movies_df["genres"]
        .str.replace("|", " ", regex=False)
        .str.lower()
        .str.strip()
    )

    tfidf = TfidfVectorizer(
        stop_words="english",
        max_features=500,
        ngram_range=(1, 1),  # Unigram saja untuk genre
    )
    genre_matrix = tfidf.fit_transform(movies_df["genres_processed"])
    return tfidf, genre_matrix
```

### Hybrid Scoring Formula

```python
def hybrid_score(user_id, movie_id, svd_model, content_model,
                  movie_features, movie_index, alpha=0.7):
    """
    Hybrid scoring: kombinasi berbobot SVD + Content-Based.

    Formula:
        score = α × normalize(svd_pred) + (1-α) × normalize(content_sim)

    Args:
        alpha: bobot SVD (0=SVD-only, 1=Content-only)
    """
    # SVD score (rating prediksi, skala 1-5)
    svd_pred = svd_model.predict(user_id, movie_id).est
    svd_norm = (svd_pred - 1) / 4  # Normalisasi ke [0, 1]

    # Content-based score (cosine similarity)
    # Ambil film yang disukai user (rating >= 4)
    # Hitung similarity rata-rata terhadap film tersebut
    user_preferred_movies = get_user_preferred_movies(user_id, threshold=4.0)
    movie_idx = movie_index[movie_id]
    movie_vector = movie_features[movie_idx]

    similarities = cosine_similarity(
        movie_vector,
        movie_features[user_preferred_movies]
    ).flatten()
    content_norm = np.mean(similarities)

    # Hybrid score
    hybrid = alpha * svd_norm + (1 - alpha) * content_norm
    return hybrid
```

---

*Project Brief ini disusun sebagai referensi teknis dan dokumentasi proyek.*  
*Untuk implementasi penuh, ikuti 8 fase implementasi secara berurutan.*  
*© 2026 · Fadil Iyad Rofid*
