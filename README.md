# Fadil Iyad Rofid — Portfolio

59 machine learning projects + 29 NLP projects. Each project is independent with `demo.py`, `server.py` (Flask REST API), `train.py`, and `src/{loader,models,pipeline}.py`.

[**View live site →**](https://fadilyadd.github.io/portfolio/) (after enabling GitHub Pages)

```
portfolio-ml/
├── Project-ML/                   # 59 ML projects
│   ├── Predictive-Analytics/    # 46 projects (classification, regression, NLP-as-ML)
│   ├── Computer-Vision/          # 2 projects (CNN, image classification)
│   ├── Time-Series-Forecasting/  # 4 projects (LSTM, demand/price forecasting)
│   ├── Recommender-Systems/      # 3 projects (SVD, hybrid)
│   └── RAG-Knowledge-Base/       # 4 projects (ChromaDB, vector search)
├── Project-NLP/                  # 29 NLP projects
│   ├── Text-Understanding/       # 18 projects (classification, sentiment, NER)
│   ├── Text-Generation/          # 6 projects (translation, summarization)
│   ├── Speech-and-Language-Quality/  # 3 projects (STT, spelling)
│   └── Conversational-AI/        # 2 projects (chatbot, topic modeling)
├── docs/                         # GitHub Pages site (GSAP, vanilla JS)
├── LICENSE
└── README.md
```

## Live Site

The `docs/` directory hosts a static site (vanilla JS + GSAP) that renders
each project as a card with category tags. To enable:

1. Push this repo to GitHub as `fadilyadd/portfolio`
2. Settings → Pages → Source: `master` branch, `/docs` folder
3. Site will be live at `https://fadilyadd.github.io/portfolio/`

## Project Layout

Each project is self-contained:

```bash
cd Project-ML/Predictive-Analytics/abalone-age-classification
python train.py    # train model
python demo.py     # run sample predictions
python server.py   # Flask API on port 6003
```

## Stack

Python 3.11, scikit-learn 1.9, TensorFlow 2.21, PyTorch, XGBoost 3.2, LightGBM 4.7, HuggingFace Transformers, Flask 3.1, FastAPI, Streamlit, ChromaDB.

## Data Sources

- **Real datasets** (Kaggle download): water-potability, loan-default, credit-card-fraud, bankruptcy, sms-spam, wine-quality, fake-news, heart-disease
- **Synthetic data** (numpy.random seed=42): all other projects

## License

MIT — see [LICENSE](LICENSE)