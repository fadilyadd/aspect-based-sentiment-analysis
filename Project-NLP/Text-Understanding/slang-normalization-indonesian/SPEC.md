# Slang Normalization Indonesian - Specification

## Goal
Normalize Indonesian slang text into formal Indonesian.

## Inputs
- Synthetic 30-pair slang-formal corpus
- Slang dictionary: ~70 entries (gw, lo, gak, udah, makasih, etc.)

## Outputs
- Formal Indonesian text
- Model confidence score

## Architecture
- Dictionary-based replacement (primary)
- TF-IDF + RandomForest classifier (secondary, 50 trees)

## Evaluation
- Dictionary accuracy on the 30-pair test set
- Manual inspection of normalization output
