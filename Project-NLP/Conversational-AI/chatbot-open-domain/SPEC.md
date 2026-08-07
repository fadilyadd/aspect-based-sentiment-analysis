# SPEC: Open-Domain Chatbot

## Project
- **Name**: chatbot-open-domain
- **Type**: NLP Fullstack
- **Port**: 7013
- **Task**: Retrieve and return bot responses to user queries

## Data
- 100 intents × 3 sample responses = 300 (user_query, bot_response) pairs
- Generated via numpy.random (seed=42)

## Architecture
- `src/loader.py` — generate & load intent corpus
- `src/models.py` — TF-IDF vectorizer + cosine similarity retriever
- `src/pipeline.py` — chat(user_query) → bot_response, score
- `src/__init__.py` — expose chat

## Model
- TF-IDF of all user queries
- Cosine similarity retrieval against stored corpus
- Return best-matching bot response

## Evaluation
- Response quality score (similarity to reference)

## API
- POST /chat { "query": "..." } → { "response": "...", "score": 0.XX }
- GET /health → { "status": "ok" }

## Success Criteria
- demo.py runs end-to-end without error
- Server starts on port 7013
- Chat returns a response with score
