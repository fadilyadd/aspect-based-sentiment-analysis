# Topic Modeling LDA - Specification

## Goal
Discover latent topics in a corpus of documents using Latent Dirichlet Allocation.

## Inputs
- Synthetic corpus: 300 documents across 5 topics (tech, health, business, sports, entertainment)
- Each document: 8-20 words drawn from topic vocabulary

## Outputs
- Per-document dominant topic with probability distribution
- Top words per topic
- Approximate topic coherence score

## Architecture
- TF-IDF vectorizer (max_features=500, bigrams)
- LatentDirichletAllocation (5 topics, 20 iterations)
- Synthetic data generation with seed=42

## Evaluation
- Topic coherence approximation (avg pairwise word similarity within topics)
- Manual inspection of top words per topic
