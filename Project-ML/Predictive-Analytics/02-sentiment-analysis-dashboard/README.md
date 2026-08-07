# 📊 Real-Time Sentiment Analysis Dashboard

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-red.svg)
![BERT](https://img.shields.io/badge/BERT-Transformer-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

> Analisis sentimen teks bahasa Indonesia secara real-time menggunakan model BERT yang telah di-fine-tune, ditampilkan melalui dashboard interaktif Streamlit + Plotly.

**[🌐 Demo Live](https://your-app.streamlit.app)** | **[📂 Dataset Kaggle](https://www.kaggle.com/datasets)** | **[🤗 HuggingFace Model](https://huggingface.co)**

---

## 🎯 Fitur

- ✅ Input teks real-time untuk analisis sentimen bahasa Indonesia
- ✅ Upload file CSV untuk analisis batch hingga ribuan data
- 📊 Dashboard interaktif: Pie Chart, Bar Chart, Line Chart, Gauge
- ☁️ Word Cloud berdasarkan label sentimen (positif, netral, negatif)
- 📈 Metrik evaluasi model: Accuracy, Precision, Recall, F1-Score
- 🎯 Confidence Score untuk setiap prediksi sentimen
- 📋 Tabel riwayat analisis hasil dengan fitur download CSV
- 🌙 Tema gelap (dark mode) Streamlit
- 📊 Confusion Matrix dan visualisasi distribusi label dataset

## 🛠️ Tech Stack

| Teknologi | Penggunaan |
|---|---|
| **Python 3.11+** | Bahasa pemrograman utama |
| **Streamlit 1.35+** | Frontend web app & UI framework |
| **Plotly** | Visualisasi data interaktif |
| **Transformers (HuggingFace)** | Model NLP BERT / RoBERTa / DistilBERT |
| **PyTorch 2.0+** | Deep learning backend |
| **Pandas / NumPy** | Manipulasi dan analisis data |
| **Scikit-learn** | Evaluasi model & baseline comparison |
| **WordCloud + Matplotlib** | Visualisasi kata dominan |
| **Kagglehub** | Download dataset dari Kaggle |
| **Git + GitHub** | Version control |
| **Streamlit Cloud / HF Spaces** | Deployment hosting |

## 📦 Instalasi

```bash
# Clone repository
git clone https://github.com/fadil-iyad/02-sentiment-analysis-dashboard.git
cd 02-sentiment-analysis-dashboard

# Buat virtual environment
python -m venv venv
source venv/bin/activate        # Linux/macOS
# venv\Scripts\activate         # Windows (CMD)
# venv\Scripts\Activate.ps1      # Windows (PowerShell)

# Install dependensi
pip install -r requirements.txt

# Download dataset dari Kaggle
python -c "import kagglehub; kagglehub.dataset_download('dataset-name')"

# Latih model (jalankan notebook atau script)
python src/train.py

# Jalankan dashboard
streamlit run app.py
```

## 🚀 Cara Penggunaan

1. **Analisis Tunggal** — Masukkan teks bahasa Indonesia pada kolom input, klik "Analisis Sentimen"
2. **Analisis Batch** — Upload file CSV dengan kolom `text`, sistem memproses semua data
3. **Dashboard Statistik** — Lihat distribusi sentimen, confusion matrix, dan metrik model
4. **Download Hasil** — Ekspor hasil analisis batch ke file CSV

## 📁 Struktur Proyek

```
02-sentiment-analysis-dashboard/
├── app.py                          # Aplikasi utama Streamlit
├── PROJECT_BRIEF.md                # Brief detail proyek
├── README.md                       # Dokumentasi ini
├── requirements.txt                # Dependensi Python
├── .gitignore                      # File yang diabaikan Git
│
├── data/                           # Dataset
│   ├── raw/                        # Dataset mentah (Kaggle)
│   └── processed/                  # Dataset hasil preprocessing
│
├── models/                         # Model tersimpan
│   ├── checkpoint/                 # Checkpoint pelatihan
│   └── saved_model/                # Model final
│
├── src/                            # Kode sumber
│   ├── __init__.py
│   ├── data_loader.py             # Load & split dataset
│   ├── preprocessing.py            # Text cleaning & normalization
│   ├── train.py                    # Fine-tune model BERT
│   ├── evaluate.py                 # Evaluasi model
│   └── inference.py                # Inference pipeline
│
├── notebooks/                      # Jupyter notebooks
│   ├── 01_eda.ipynb               # Eksplorasi Data Analysis
│   ├── 02_preprocessing.ipynb     # Preprocessing pipeline
│   └── 03_training.ipynb          # Pelatihan model
│
├── tests/                          # Unit test
│   ├── test_preprocessing.py
│   ├── test_inference.py
│   └── test_app.py
│
└── assets/                         # Aset statis
    ├── demo.gif                    # GIF demo aplikasi
    └── logo.png                    # Logo proyek
```

## 📊 Hasil Model

| Metrik | Nilai |
|---|---|
| **Accuracy** | ~87.5% |
| **Precision** | ~88.1% |
| **Recall** | ~86.2% |
| **F1-Score** | ~87.1% |

> ⚠️ Nilai metrik di atas adalah target baseline. Nilai aktual bergantung pada dataset dan konfigurasi pelatihan.

## 🔬 Alur Kerja Proyek

```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│   Dataset    │───▶│ Preprocessing │───▶│   Training    │
│   (Kaggle)   │    │  (EDA+Cleans) │    │   (BERT)      │
└──────────────┘    └──────────────┘    └──────┬───────┘
                                                │
                   ┌──────────────┐    ┌───────▼───────┐
                   │  Deployment  │◀───│  Evaluation   │
                   │  (Streamlit)  │    │  (Metrics)    │
                   └──────────────┘    └───────────────┘
```

## 🤝 Kontribusi

Kontribusi terbuka! Silakan buat pull request atau buka issue untuk:

- Penambahan dataset baru
- Optimasi model
- Fitur baru
- Bug fix

## 📄 Lisensi

Proyek ini menggunakan lisensi **MIT License**.

## 🙏 Acknowledgments

- **Dataset:** Indonesian Sentiment Dataset — Kaggle
- **Model:** `indobenchmark/indobert-base-p1` — IndoBERT dari IndoB enca
- **Library:** HuggingFace Transformers, Streamlit, Plotly, PyTorch
- **Inspiration:** Numerous open-source NLP projects dan penelitian analisis sentimen

---

*Made with ❤️ by **Fadil Iyad Rofid** | Powered by Streamlit + BERT + Plotly*
