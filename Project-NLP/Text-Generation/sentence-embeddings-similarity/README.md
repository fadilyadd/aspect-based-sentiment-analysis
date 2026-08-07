# Sentence Embeddings Similarity

NLP regression: predict semantic similarity between sentence pairs using TF-IDF cosine + RandomForestRegressor.

## Quick Start

```bash
cd sentence-embeddings-similarity
pip install -r requirements.txt
python train.py
python demo.py
```

## API (port 7023)

```bash
python server.py
curl -X POST http://localhost:7023/similarity -H "Content-Type: application/json" -d '{"sentence1": "The cat sleeps on the mat", "sentence2": "A feline rests on the rug"}'
```

## Project Structure

```
sentence-embeddings-similarity/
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
