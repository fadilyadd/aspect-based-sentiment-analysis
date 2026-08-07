# Language Model Fine-tuning

NLP regression: evaluate text completion quality using N-gram perplexity scoring.

## Quick Start

```bash
cd language-model-finetuning
pip install -r requirements.txt
python train.py
python demo.py
```

## API (port 7022)

```bash
python server.py
curl -X POST http://localhost:7022/evaluate -H "Content-Type: application/json" -d '{"prompt": "The weather is", "completion": "very nice today."}'
```

## Project Structure

```
language-model-finetuning/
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
