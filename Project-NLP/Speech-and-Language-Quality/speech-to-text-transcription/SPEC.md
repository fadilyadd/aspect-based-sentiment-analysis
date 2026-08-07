# Speech-to-Text Transcription - Specification

## Goal
Map audio features to text transcriptions using a RandomForest classifier.

## Inputs
- Synthetic 39-dimensional audio feature vectors (mfcc means + stds + delta1)
- 200 samples, 12 text classes

## Outputs
- Predicted transcription string
- Confidence score
- Top 3 candidate transcriptions

## Architecture
- RandomForestClassifier (100 trees)
- Each class has a distinct feature mean vector for predictable mapping

## Evaluation
- Holdout test accuracy (20% split)
