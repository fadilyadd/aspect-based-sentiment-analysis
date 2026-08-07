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
