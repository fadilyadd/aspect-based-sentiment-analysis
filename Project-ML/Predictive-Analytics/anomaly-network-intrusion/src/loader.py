"""Data loader for Network Intrusion Anomaly Detection."""
import numpy as np
import pandas as pd

PROTOCOLS = {0: 'tcp', 1: 'udp', 2: 'icmp'}
SERVICES = {0: 'http', 1: 'ftp', 2: 'smtp', 3: 'ssh', 4: 'dns'}
FEATURE_COLS = ['duration', 'protocol_type', 'service', 'src_bytes', 'dst_bytes', 'count', 'same_srv_rate']
TARGET_COL = 'label'


def load_synthetic(n_samples=1000, seed=42):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, size=n_samples)
    duration = np.where(labels == 1, rng.exponential(50, n_samples), rng.exponential(0.5, n_samples))
    src_bytes = np.where(labels == 1, rng.lognormal(8, 2, n_samples), rng.lognormal(4, 1, n_samples))
    dst_bytes = np.where(labels == 1, rng.lognormal(9, 2, n_samples), rng.lognormal(5, 1, n_samples))
    proto = rng.integers(0, 3, size=n_samples)
    svc = rng.integers(0, 5, size=n_samples)
    count = np.where(labels == 1, rng.integers(10, 500, n_samples), rng.integers(1, 10, n_samples))
    same_srv = np.where(labels == 1, rng.uniform(0, 0.3, n_samples), rng.uniform(0.6, 1, n_samples))
    df = pd.DataFrame({
        'duration': np.clip(duration, 0, 10000),
        'protocol_type': proto,
        'service': svc,
        'src_bytes': np.clip(src_bytes, 0, 1e8),
        'dst_bytes': np.clip(dst_bytes, 0, 1e8),
        'count': np.clip(count, 0, 1000),
        'same_srv_rate': np.clip(same_srv, 0, 1),
        'label': np.where(labels == 1, 'anomaly', 'normal')
    })
    return df


def get_train_test(df, target_col=TARGET_COL):
    from sklearn.model_selection import train_test_split
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
