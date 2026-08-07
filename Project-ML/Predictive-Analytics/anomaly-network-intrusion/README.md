# Network Intrusion Anomaly Detection

ML-powered network intrusion detection using traffic analysis.

## Quick Start

```bash
pip install -r requirements.txt
python train.py     # Train and save models
python demo.py      # Test predictions
python server.py    # Start API server on port 6013
```

## API

```bash
curl -X POST http://localhost:6013/predict \
  -H "Content-Type: application/json" \
  -d '{"duration":0,"protocol_type":1,"service":2,"src_bytes":500,"dst_bytes":1000,"count":5,"same_srv_rate":0.8}'
```

## Models
- IsolationForest
- RandomForestClassifier
