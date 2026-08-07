# Indonesian Profanity Filter

NLP binary classification + text sanitization: detect and sanitize Indonesian profanity using keyword matching + RandomForest.

## Quick Start

```bash
cd profanity-filter-indonesian
pip install -r requirements.txt
python train.py
python demo.py
```

## API (port 7025)

```bash
python server.py
curl -X POST http://localhost:7025/filter -H "Content-Type: application/json" -d '{"text": "Ini adalah teks yang sangat buruk"}'
```

## Project Structure

```
profanity-filter-indonesian/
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
