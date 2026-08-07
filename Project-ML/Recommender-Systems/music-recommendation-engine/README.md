# 🎵 Music Recommendation Engine

> Hybrid music recommendation API using collaborative filtering + content-based NearestNeighbors.

[![Python 3.11](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4+-green.svg)](https://scikit-learn.org/)
[![Flask](https://img.shields.io/badge/flask-3.0+-red.svg)](https://flask.palletsprojects.com/)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 📋 Overview

A hybrid music recommendation system combining **collaborative filtering** (user-user similarity via play history) with **content-based filtering** (song-song similarity via feature vectors). Uses sklearn NearestNeighbors for efficient similarity search. Inspired by the Million Song Dataset schema.

## 📊 Dataset

- **Source**: Synthetic dataset inspired by [Million Song Dataset (Kaggle)](https://www.kaggle.com/c/msdchallenge8k)
- **Schema**: user_id, song_id, artist_name, title, play_count, duration, like
- **Default scale**: 1,000 users × 5,000 songs × 50,000 interactions
- **Features**: mean_play_count, std_play_count, mean_duration, interaction_count

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the model

```bash
python train.py
```

### 3. Run the API server

```bash
python server.py
```

### 4. Run the demo

```bash
python demo.py
```

### 5. Query the API

```bash
# Health check
curl http://localhost:5018/health

# Get recommendations for a user
curl -X POST http://localhost:5018/recommend \
  -H "Content-Type: application/json" \
  -d '{"user_id": "user_0", "n": 5}'

# Find similar songs
curl -X POST http://localhost:5018/similar \
  -H "Content-Type: application/json" \
  -d '{"song_id": "song_0", "n": 5}'

# Predict rating
curl -X POST http://localhost:5018/predict_rating \
  -H "Content-Type: application/json" \
  -d '{"user_id": "user_0", "song_id": "song_1"}'
```

## 📈 Model Performance

| Metric            | Value    |
|-------------------|----------|
| Hit Rate @ 10     | ~0.25    |
| Catalog Coverage  | ~0.40    |

*Results may vary slightly due to synthetic data generation randomness.*

## 🏗️ Architecture

```
music-recommendation-engine/
├── server.py          # Flask API server (port 5018)
├── train.py           # Standalone training script
├── demo.py            # End-to-end pipeline demo
├── requirements.txt   # Python dependencies
├── README.md
├── .gitignore
├── data/
│   └── music_interactions.csv  (auto-generated if missing)
├── models/
│   ├── nn_songs.pkl             (content-based NearestNeighbors)
│   ├── nn_users.pkl             (collaborative NearestNeighbors)
│   ├── music_recommender_meta.pkl
│   └── user_item_matrix.npy
└── src/
    ├── loader.py    # Data loading & synthetic generation
    ├── models.py    # Hybrid recommender (collab + content)
    └── pipeline.py  # End-to-end pipeline orchestration
```

## 🔌 API Reference

### `GET /health`
Returns service health status.

### `POST /recommend`
Get personalized song recommendations for a user.

### `POST /similar`
Find songs similar to a given song by content features.

### `POST /predict_rating`
Predict a rating (play count proxy) for a user-song pair.

## 📝 License

MIT
