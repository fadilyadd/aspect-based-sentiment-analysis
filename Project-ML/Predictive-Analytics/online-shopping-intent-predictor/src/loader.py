import numpy as np, pandas as pd, os

def generate_synthetic():
    np.random.seed(42)
    n = 12330
    months = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
    visitor_types = ['Returning_Visitor','New_Visitor','Other']
    months_map = {'Jan':1,'Feb':2,'Mar':3,'Apr':4,'May':5,'June':6,'Jul':7,'Aug':8,'Sep':9,'Oct':10,'Nov':11,'Dec':12}

    df = pd.DataFrame({
        'Administrative': np.random.poisson(3.5, n),
        'Administrative_Duration': np.random.exponential(80, n),
        'Informational': np.random.poisson(1.5, n),
        'Informational_Duration': np.random.exponential(30, n),
        'ProductRelated': np.random.poisson(30, n),
        'ProductRelated_Duration': np.random.exponential(500, n),
        'BounceRates': np.random.beta(2, 8, n) * 0.2,
        'ExitRates': np.random.beta(3, 7, n) * 0.2,
        'PageValues': np.random.exponential(5, n),
        'SpecialDay': np.random.choice([0.0, 0.2, 0.4, 0.6, 0.8, 1.0], n, p=[0.7,0.06,0.06,0.06,0.06,0.06]),
        'Month': np.random.choice(list(months_map.keys()), n),
        'OperatingSystems': np.random.choice([1,2,3,4,5,6,7,8], n, p=[0.5,0.2,0.05,0.15,0.03,0.02,0.03,0.02]),
        'Browser': np.random.choice([1,2,3,4,5,6,7,10,11,12,13], n),
        'Region': np.random.choice(range(1,10), n),
        'TrafficType': np.random.choice(range(1,20), n),
        'VisitorType': np.random.choice(visitor_types, n, p=[0.6,0.3,0.1]),
        'Weekend': np.random.choice([True, False], n, p=[0.25, 0.75]),
    })

    # Encode Month
    df['Month'] = df['Month'].map(months_map)
    df['Weekend'] = df['Weekend'].astype(int)
    df['VisitorType_Returning'] = (df['VisitorType'] == 'Returning_Visitor').astype(int)
    df['VisitorType_New'] = (df['VisitorType'] == 'New_Visitor').astype(int)

    # Target: Revenue based on PageValues, duration, and returning visitor signals
    score = (
        df['PageValues'] / (df['PageValues'].max() + 1) * 3 +
        df['ProductRelated_Duration'] / (df['ProductRelated_Duration'].max() + 1) * 2 +
        df['ProductRelated'] / (df['ProductRelated'].max() + 1) * 1.5 +
        df['VisitorType_Returning'] * 0.5 +
        df['Weekend'] * 0.3 -
        df['BounceRates'] / df['BounceRates'].max() * 1.5 -
        df['ExitRates'] / df['ExitRates'].max() * 1.0
    )
    prob = 1 / (1 + np.exp(-(score - score.mean()) / score.std() * 1.5))
    df['Revenue'] = (np.random.random(n) < prob).astype(int)

    return df

def load_data():
    data_path = os.path.join(os.path.dirname(__file__), 'data', 'dataset.csv')
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
    else:
        df = generate_synthetic()
        os.makedirs(os.path.join(os.path.dirname(__file__), 'data'), exist_ok=True)
        df.to_csv(data_path, index=False)

    target_col = 'Revenue'
    feature_cols = [
        'Administrative','Administrative_Duration','Informational','Informational_Duration',
        'ProductRelated','ProductRelated_Duration','BounceRates','ExitRates','PageValues',
        'SpecialDay','Month','OperatingSystems','Browser','Region','TrafficType',
        'Weekend','VisitorType_Returning','VisitorType_New'
    ]
    X = df[feature_cols]
    y = df[target_col]
    return X, y, feature_cols
