import numpy as np, pandas as pd, os

def generate_synthetic():
    np.random.seed(42)
    n = 10000

    workload_types = ['web', 'database', 'batch', 'streaming']
    regions = ['us-east-1', 'us-west-2', 'eu-west-1', 'ap-southeast-1']
    os_types = ['linux', 'windows', 'centos']

    df = pd.DataFrame({
        'vcpus': np.random.choice([1, 2, 4, 8, 16, 32, 64], n, p=[0.25, 0.25, 0.20, 0.15, 0.08, 0.05, 0.02]),
        'memory_gb': np.random.choice([1, 2, 4, 8, 16, 32, 64, 128], n,
            p=[0.20, 0.20, 0.25, 0.15, 0.10, 0.06, 0.03, 0.01]),
        'storage_gb': np.random.choice([0, 50, 100, 200, 500, 1000], n,
            p=[0.30, 0.20, 0.25, 0.12, 0.08, 0.05]),
        'network_mbps': np.random.choice([100, 500, 1000, 5000, 10000], n,
            p=[0.25, 0.35, 0.25, 0.10, 0.05]),
        'workload_type': np.random.choice(workload_types, n),
        'region': np.random.choice(regions, n),
        'os_type': np.random.choice(os_types, n, p=[0.60, 0.25, 0.15]),
        'auto_scaling': np.random.choice([0, 1], n, p=[0.40, 0.60]),
        'burst_mode': np.random.choice([0, 1], n, p=[0.70, 0.30]),
    })

    # Encode categoricals
    df['wt_web'] = (df['workload_type'] == 'web').astype(int)
    df['wt_database'] = (df['workload_type'] == 'database').astype(int)
    df['wt_batch'] = (df['workload_type'] == 'batch').astype(int)
    df['wt_streaming'] = (df['workload_type'] == 'streaming').astype(int)
    df['region_use1'] = (df['region'] == 'us-east-1').astype(int)
    df['region_usw2'] = (df['region'] == 'us-west-2').astype(int)
    df['region_euw1'] = (df['region'] == 'eu-west-1').astype(int)
    df['os_linux'] = (df['os_type'] == 'linux').astype(int)
    df['os_windows'] = (df['os_type'] == 'windows').astype(int)

    # CPU utilization based on workload and instance size
    base_util = np.zeros(n)
    base_util += df['vcpus'] * 3.0
    base_util += df['memory_gb'] * 0.8
    base_util += df['wt_web'] * 30
    base_util += df['wt_database'] * 60
    base_util += df['wt_batch'] * 85
    base_util += df['wt_streaming'] * 70
    base_util -= df['auto_scaling'] * 15
    base_util += df['burst_mode'] * 10
    base_util += np.random.normal(0, 10, n)
    df['cpu_utilization_pct'] = np.clip(base_util, 5, 98)

    # Cost: based on vcpus, memory, storage, region, os
    base_cost = (
        df['vcpus'] * 0.05 +
        df['memory_gb'] * 0.01 +
        df['storage_gb'] * 0.0001 +
        df['region_use1'] * 0.0 +
        df['region_usw2'] * 0.02 +
        df['region_euw1'] * 0.03 +
        df['os_windows'] * 0.08 +
        df['os_linux'] * 0.0 +
        np.random.uniform(0.005, 0.03, n)
    )
    # Burst mode costs more
    base_cost += df['burst_mode'] * 0.01
    # Auto-scaling means on-demand pricing
    base_cost += df['auto_scaling'] * 0.005
    df['cost_per_hour_usd'] = np.clip(base_cost, 0.01, 10.0)

    # Keep only final feature columns
    feature_cols = [
        'vcpus', 'memory_gb', 'storage_gb', 'network_mbps',
        'wt_web', 'wt_database', 'wt_batch', 'wt_streaming',
        'region_use1', 'region_usw2', 'region_euw1',
        'os_linux', 'os_windows',
        'auto_scaling', 'burst_mode'
    ]
    return df[feature_cols + ['cpu_utilization_pct', 'cost_per_hour_usd']]

def load_data():
    data_path = os.path.join(os.path.dirname(__file__), 'data', 'dataset.csv')
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
    else:
        df = generate_synthetic()
        os.makedirs(os.path.join(os.path.dirname(__file__), 'data'), exist_ok=True)
        df.to_csv(data_path, index=False)

    target_cols = ['cpu_utilization_pct', 'cost_per_hour_usd']
    feature_cols = [
        'vcpus', 'memory_gb', 'storage_gb', 'network_mbps',
        'wt_web', 'wt_database', 'wt_batch', 'wt_streaming',
        'region_use1', 'region_usw2', 'region_euw1',
        'os_linux', 'os_windows',
        'auto_scaling', 'burst_mode'
    ]
    X = df[feature_cols]
    y = df[target_cols]
    return X, y, feature_cols
