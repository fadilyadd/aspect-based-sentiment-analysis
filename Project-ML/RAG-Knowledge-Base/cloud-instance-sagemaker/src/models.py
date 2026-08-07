import numpy as np, pandas as pd, os, joblib, lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

class CloudInstanceModel:
    def __init__(self, model_path=None):
        self.model_path = model_path or os.path.join(
            os.path.dirname(os.path.dirname(__file__)), 'models', 'cloud_instance.pkl'
        )
        self.cpu_model = None
        self.cost_model = None

    def train(self, X, y):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        params = dict(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=8,
            num_leaves=63,
            min_child_samples=10,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.05,
            reg_lambda=0.05,
            random_state=42,
            verbose=-1,
            n_jobs=-1
        )

        self.cpu_model = lgb.LGBMRegressor(**params)
        self.cpu_model.fit(X_train, y_train['cpu_utilization_pct'])

        self.cost_model = lgb.LGBMRegressor(**params)
        self.cost_model.fit(X_train, y_train['cost_per_hour_usd'])

        return self._evaluate(X_test, y_test)

    def _evaluate(self, X_test, y_test):
        cpu_pred = self.cpu_model.predict(X_test)
        cost_pred = self.cost_model.predict(X_test)

        def metrics(y_true, y_pred, target):
            return {
                f'{target}_mae': mean_absolute_error(y_true, y_pred),
                f'{target}_rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
                f'{target}_r2': r2_score(y_true, y_pred),
            }

        m = metrics(y_test['cpu_utilization_pct'], cpu_pred, 'cpu')
        m.update(metrics(y_test['cost_per_hour_usd'], cost_pred, 'cost'))
        return m

    def predict(self, X):
        if isinstance(X, dict):
            X = pd.DataFrame([X])
        cpu = float(self.cpu_model.predict(X)[0])
        cost = float(self.cost_model.predict(X)[0])
        return {
            'cpu_utilization_pct': round(cpu, 2),
            'cost_per_hour_usd': round(cost, 4),
            'cpu_utilization_label': 'Low' if cpu < 30 else ('Medium' if cpu < 70 else 'High'),
            'cost_label': 'Budget' if cost < 0.1 else ('Standard' if cost < 1.0 else 'Premium')
        }

    def save(self):
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        joblib.dump({'cpu': self.cpu_model, 'cost': self.cost_model}, self.model_path)

    def load(self):
        data = joblib.load(self.model_path)
        self.cpu_model = data['cpu']
        self.cost_model = data['cost']
