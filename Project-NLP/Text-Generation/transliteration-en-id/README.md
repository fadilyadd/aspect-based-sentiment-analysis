# English to Indonesian Transliteration

NLP sequence-to-sequence: convert English words to Indonesian phonetic spellings using rule-based character mapping.

## Quick Start

```bash
cd transliteration-en-id
pip install -r requirements.txt
python train.py
python demo.py
```

## API (port 7024)

```bash
python server.py
curl -X POST http://localhost:7024/transliterate -H "Content-Type: application/json" -d '{"word": "javascript"}'
```

## Project Structure

```
transliteration-en-id/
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
