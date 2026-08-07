# Named-Entity Recognition (BERT-style)
NLP project: NER with rule-based + CRF fallback. Token-level PER/LOC/ORG/O tagging.

## Quick Start
```bash
pip install -r requirements.txt
python train.py
python server.py &   # starts on port 7002
curl -X POST http://localhost:7002/predict -H "Content-Type: application/json" -d "{\"sentence\":\"John works at Google in San Francisco\"}"
python demo.py
```

## Project Structure
- `src/loader.py` - synthetic NER data generation
- `src/models.py` - rule-based + RandomForest model
- `src/pipeline.py` - end-to-end NER pipeline
- `server.py` - Flask API
- `demo.py` - evaluation demo
- `train.py` - model training script
