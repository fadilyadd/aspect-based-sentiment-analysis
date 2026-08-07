# Project: Network Intrusion Anomaly Detection
## Type: Binary Classification
## Description
Detects network intrusions/anomalies based on traffic features.
## Features
- duration, protocol_type, service, src_bytes, dst_bytes, count, same_srv_rate
## Models
- IsolationForest
- RandomForestClassifier
## Metrics
- Precision, Recall, F1-Score
## Data
- Synthetic: 1000 samples, seed=42
## API
- POST /predict — JSON input → normal/anomaly
- GET /health — health check
## Port
- 6013
