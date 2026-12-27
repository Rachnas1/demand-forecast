"""The methods being compared, and how they are scored."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42

BASELINES = {
    "Same hour yesterday": "demand_1d_ago",
    "Same hour last week": "demand_7d_ago",
}


def candidates():
    calendar = ["hour", "weekday"]
    return {
        "Ridge regression": make_pipeline(
            ColumnTransformer(
                [("calendar", OneHotEncoder(handle_unknown="ignore"), calendar)],
                remainder=StandardScaler(),
            ),
            Ridge(),
        ),
        "Random forest": RandomForestRegressor(
            n_estimators=100, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=SEED
        ),
        "Gradient boosting": HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, random_state=SEED
        ),
    }


def score(actual, predicted):
    error = np.asarray(actual) - np.asarray(predicted)
    result = {
        "MAE": np.mean(np.abs(error)),
        "RMSE": np.sqrt(np.mean(error**2)),
        "MAPE": np.mean(np.abs(error / np.asarray(actual))) * 100,
    }
    # Parallel training can change the last few digits, so they are not kept.
    return {name: round(float(value), 3) for name, value in result.items()}
