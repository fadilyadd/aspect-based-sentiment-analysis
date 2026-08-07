# Text Style Transfer
NLP project: transfer text between formal/informal styles using rule-based word replacement.

## Quick Start
```bash
pip install -r requirements.txt
python train.py
python server.py &   # starts on port 7005
curl -X POST http://localhost:7005/transfer -H "Content-Type: application/json" -d "{\"text\":\"I would like to request a meeting\",\"from_style\":\"formal\",\"to_style\":\"informal\"}"
python demo.py
```

## Project Structure
- `src/loader.py` - synthetic style transfer data generation
- `src/models.py` - rule-based style transfer dictionaries
- `src/pipeline.py` - end-to-end style transfer pipeline
- `server.py` - Flask API
- `demo.py` - evaluation demo
- `train.py` - generates transfer mappings
