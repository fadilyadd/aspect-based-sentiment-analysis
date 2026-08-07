# ─────────────────────────────────────────────
# AI Resume Screener & Job Fit Analyzer
# (Penyaring Resume & Analis Kecocokan Pekerjaan Berbasis AI)
# ─────────────────────────────────────────────

## Project Overview

Membuat sistem AI yang secara otomatis:
1. Mengekstrak informasi dari resume (nama, email, skill, pengalaman, pendidikan)
2. Mendeteksi skill yang dibutuhkan dari job description
3. Menghitung job fit score (0-100) berdasarkan kemiripan
4. Meranking kandidat dari yang paling cocok ke paling tidak cocok
5. Melakukan screening awal otomatis: reject/hold/advance

## Tech Stack

- **Language**: Python 3.11
- **NLP**: sentence-transformers (all-MiniLM-L6-v2), spaCy, TF-IDF
- **ML Models**: Scikit-learn, XGBoost
- **API**: FastAPI + Uvicorn
- **Frontend**: HTML + Vanilla JS (SPA sederhana)
- **Embedding DB**: FAISS (opsional, untuk similarity search skala besar)
- **Tracking**: MLflow
- **Testing**: pytest

## Dataset Strategy

Karena ini portfolio project, kita akan:
1. Gunakan dataset open-source (Kaggle: Resume Screening Dataset)
2. Generate synthetic job descriptions
3. Buat pasangan resume-JD yang sudah di-label manual (fit/not fit)
4. Split: train (80%) / validation (10%) / test (10%)

## Success Metrics

- Job Fit Score: MAE < 10, R² > 0.85
- Skill Detection: F1-Score > 0.90
- Classification (advance/reject): Accuracy > 85%, AUC-ROC > 0.90
- API Latency: < 500ms per resume

## Project Structure

```
ai-resume-screener/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── data/
│   ├── raw/                    # Dataset mentah
│   ├── processed/              # Data yang sudah dibersihkan
│   └── samples/                # Contoh resume & JD
├── notebooks/
│   ├── 01_eda.ipynb           # Eksplorasi data
│   ├── 02_feature_engineering.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_evaluation.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py              # Config central
│   ├── data_loader.py         # Load & split data
│   ├── preprocessing.py       # Text cleaning, NLP
│   ├── feature_engineering.py # Embeddings, TF-IDF, skill extraction
│   ├── models/
│   │   ├── __init__.py
│   │   ├── skill_classifier.py    # Multi-label skill detection
│   │   ├── job_fit_scorer.py      # Regression: fit score 0-100
│   │   └── screening_classifier.py # Classification: advance/reject
│   ├── evaluation.py         # Metrics, confusion matrix
│   └── utils.py
├── api/
│   ├── __init__.py
│   ├── main.py               # FastAPI app
│   ├── schemas.py             # Pydantic models
│   ├── routes/
│   │   ├── __init__.py
│   │   ├── analyze.py         # POST /analyze
│   │   ├── batch.py           # POST /batch
│   │   └── health.py          # GET /health
│   └── services/
│       ├── __init__.py
│       └── resume_analyzer.py # Core logic
├── web/
│   ├── index.html             # Single page app
│   ├── static/
│   │   ├── style.css
│   │   └── app.js
│   └── templates/             # Jinja2 templates
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_preprocessing.py
│   ├── test_feature_engineering.py
│   ├── test_models.py
│   └── test_api.py
├── mlruns/                    # MLflow artifacts
├── models/                    # Saved model artifacts
│   ├── skill_classifier/
│   ├── job_fit_scorer/
│   └── screening_classifier/
└── docs/
    ├── architecture.md
    ├── api_spec.md
    └── deployment.md
```

## Workflow

### Phase 1: Data Collection & EDA
- Download Kaggle Resume Dataset
- Generate synthetic JD dari sample job postings
- Labeling: human annotation untuk 500 pasang resume-JD
- EDA: distribusi skill, panjang teks, missing values

### Phase 2: Feature Engineering
- Text preprocessing: lowercase, remove special chars, lemmatization
- Skill extraction: rule-based (keyword matching) + ML classifier
- Embeddings: sentence-transformers untuk semantic similarity
- TF-IDF untuk skill matching

### Phase 3: Model Training
- Model 1: Multi-label classifier (skill detection) - XGBoost
- Model 2: Regressor (job fit score 0-100) - XGBoost Regressor
- Model 3: Classifier (advance/reject) - LightGBM
- Track semua experiment dengan MLflow

### Phase 4: API Development
- FastAPI endpoints
- Request validation dengan Pydantic
- Background tasks untuk batch processing
- Swagger docs otomatis

### Phase 5: Frontend
- Upload resume (PDF/DOCX/TXT)
- Input job description
- Tampilkan hasil: fit score, skill match, recommendation

### Phase 6: Deployment
- Docker containerization
- Docker Compose untuk local dev
- Instructions untuk deploy ke Railway/Render/HuggingFace Spaces

## References

- Kaggle Resume Screening Dataset
- sentence-transformers: "All-MiniLM-L6-v2"
- XGBoost Multi-Label Classification
- FastAPI Best Practices
