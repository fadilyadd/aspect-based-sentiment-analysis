# Emotion Detection from Text

NLP classification: detect emotion (happy/sad/angry/fearful/surprised/neutral) from text using TF-IDF + RandomForest.

## Quick Start

```bash
cd emotion-detection-text
pip install -r requirements.txt
python train.py
python demo.py
```

## API (port 7021)

```bash
python server.py
curl -X POST http://localhost:7021/predict -H "Content-Type: application/json" -d '{"text": "I am so happy today!"}'
```

## Project Structure

```
emotion-detection-text/
├── demo.py
├── server.py
├── train.py
├── src/
│   ├── __init__.py
│   ├── loader.py
│   ├── models.py
│   └── pipeline.py
├── models/
├── README.md
├── SPEC.md
├── LICENSE
└── requirements.txt
```
