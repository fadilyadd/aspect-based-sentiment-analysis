# ☁️ Cloud Instance SageMaker Predictor

![Python](https://img.shields.io/badge/Python-3.11-blue)
![LightGBM](https://img.shields.io/badge/LightGBM-v4.3-brightgreen)
![Flask](https://img.shields.io/badge/Flask-v3.0-red)
![License](https://img.shields.io/badge/License-MIT-green)

Multi-output regression model that predicts CPU utilization and hourly cost for cloud instances based on workload and hardware configuration — ideal for AWS SageMaker instance planning and cost optimization.

## 📊 Dataset

- **Records**: 10,000 synthetic cloud configurations
- **Targets**: `cpu_utilization_pct`, `cost_per_hour_usd`
- **Features (15)**:
  - Hardware: vcpus, memory_gb, storage_gb, network_mbps
  - Workload: workload_type (web/database/batch/streaming)
  - Region: region (us-east-1, us-west-2, eu-west-1, ap-southeast-1)
  - OS: os_type (linux/windows/centos)
  - Scaling: auto_scaling, burst_mode

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train model
python train.py

# Run API server (port 5028)
python server.py

# Run demo predictions
python demo.py
```

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| POST | `/predict` | Predict CPU utilization + cost |

### `/predict` Request Example
```json
{
  "vcpus": 8, "memory_gb": 16, "storage_gb": 100, "network_mbps": 1000,
  "wt_web": 1, "wt_database": 0, "wt_batch": 0, "wt_streaming": 0,
  "region_use1": 1, "region_usw2": 0, "region_euw1": 0,
  "os_linux": 1, "os_windows": 0,
  "auto_scaling": 1, "burst_mode": 0
}
```

### Response
```json
{
  "cpu_utilization_pct": 72.35,
  "cost_per_hour_usd": 0.5234,
  "cpu_utilization_label": "Medium",
  "cost_label": "Standard"
}
```

## 📈 Model Performance

| Target | Metric | Score |
|--------|--------|-------|
| CPU Utilization | MAE | ~3–5% |
| CPU Utilization | RMSE | ~6–8% |
| CPU Utilization | R² | ~0.92 |
| Cost | MAE | ~$0.02 |
| Cost | RMSE | ~$0.03 |
| Cost | R² | ~0.95 |

*(Based on 80/20 train-test split)*

## 🏗️ Architecture

```
cloud-instance-sagemaker/
├── server.py          # Flask API server
├── train.py           # Training script
├── demo.py            # Demo predictions
├── src/
│   ├── loader.py      # Data loading + synthetic generation
│   ├── models.py      # LightGBM multi-output model
│   └── pipeline.py    # End-to-end training pipeline
├── data/
│   └── dataset.csv    # Training data
├── models/
│   └── cloud_instance.pkl
├── requirements.txt
├── .gitignore
└── README.md
```

## 🧠 Model Details

- **Algorithm**: Dual LightGBM Regressors (one per target)
- **Hyperparameters**: 300 trees, learning_rate=0.05, max_depth=8, num_leaves=63
- **Train/Test Split**: 80/20
- **Features**: 15 encoded numeric features

## 🔧 Development

```bash
# Run demo predictions
python demo.py

# Start server
python server.py

# Retrain from scratch
python train.py
```
