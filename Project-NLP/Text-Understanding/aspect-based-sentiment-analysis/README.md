# Aspect-Based Sentiment Analysis
NLP project: ABSA with TF-IDF + LogisticRegression per aspect.

## Quick Start
```bash
pip install -r requirements.txt
python train.py
python server.py &   # starts on port 7001
curl -X POST http://localhost:7001/predict -H "Content-Type: application/json" -d "{\"review\":\"The service was great but food was mediocre\",\"rating\":3}"
python demo.py
```

## Project Structure
- `src/loader.py` - synthetic data generation
- `src/models.py` - TF-IDF + LogisticRegression per aspect
- `src/pipeline.py` - end-to-end prediction pipeline
- `server.py` - Flask API
- `demo.py` - evaluation demo
- `train.py` - model training script
