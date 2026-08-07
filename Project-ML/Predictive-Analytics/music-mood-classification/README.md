# Music Mood Classification

ML multiclass classification project classifying music tracks by mood.

## Quick Start

```bash
pip install -r requirements.txt
python train.py      # train models
python demo.py        # run demo
python server.py      # start API server (port 6024)
```

## API

```
GET  /health
POST /predict  {"tempo":120,"energy":0.8,"loudness":-5,"valence":0.7,"danceability":0.6,"acousticness":0.1,"instrumentalness":0.0,"speechiness":0.05}
```

## Models: RandomForestClassifier, GradientBoostingClassifier

## Metric: Classification Report
