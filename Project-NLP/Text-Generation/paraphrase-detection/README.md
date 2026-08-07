# Paraphrase Detection
NLP project: detect paraphrases with TF-IDF cosine similarity + RandomForest.

## Quick Start
```bash
pip install -r requirements.txt
python train.py
python server.py &   # starts on port 7003
curl -X POST http://localhost:7003/predict -H "Content-Type: application/json" -d "{\"sentence1\":\"The cat sat on the mat\",\"sentence2\":\"A feline rested on the rug\"}"
python demo.py
```

## Project Structure
- `src/loader.py` - synthetic paraphrase data generation
- `src/models.py` - TF-IDF + cosine + RandomForest
- `src/pipeline.py` - end-to-end prediction pipeline
- `server.py` - Flask API
- `demo.py` - evaluation demo
- `train.py` - model training script
