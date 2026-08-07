# Spelling Correction Grammar - Specification

## Goal
Correct misspelled English words using word frequency dictionary + edit distance.

## Inputs
- 20 hand-crafted misspelled-corrected sentence pairs (synthetic)
- Word frequency vocabulary of ~120 common English words

## Outputs
- Corrected sentence with proper capitalization preserved

## Algorithm
- Tokenize sentence into words and punctuation
- For each word: if not in vocab, find closest match (edit distance <= 2) by frequency
- Preserve original capitalization

## Evaluation
- Per-sentence correction accuracy on the 20-pair test set
