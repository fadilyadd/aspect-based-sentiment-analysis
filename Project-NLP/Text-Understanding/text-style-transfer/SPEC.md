# SPEC: Text Style Transfer

## Project Overview
Transfer text between formal and informal styles using rule-based word replacement.
Full pipeline: synthetic data → rule-based transfer → Flask API.

## Synthetic Data
- 400 sentences (200 formal, 200 informal)
- Fields: original_style, text, transformed_style, transformed_text

## Model
- Dictionary-based word replacement (contractions, pronouns, vocabulary)
- BLEU-like n-gram overlap evaluation

## Ports
- Server: 7005

## Success Criteria
- demo.py runs without error, reports style transfer quality
- server.py starts, /transfer endpoint works
