# Extractive Question Answering
NLP project: predict answer spans in context paragraphs. Keyword overlap + RandomForest span prediction.

## Quick Start
```bash
pip install -r requirements.txt
python train.py
python server.py &   # starts on port 7004
curl -X POST http://localhost:7004/predict -H "Content-Type: application/json" -d "{\"context\":\"Paris is the capital of France and a major European city.\",\"question\":\"What is the capital of France?\"}"
python demo.py
```

## Project Structure
- `src/loader.py` - synthetic QA data generation
- `src/models.py` - keyword overlap + RandomForest
- `src/pipeline.py` - end-to-end QA pipeline
- `server.py` - Flask API
- `demo.py` - evaluation demo
- `train.py` - model training script
