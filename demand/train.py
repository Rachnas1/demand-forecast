"""Choose a model on past data, then test it once on 2014.

Run with: python -m demand.train
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from .data import LOCAL_ZONE, ROOT, load_hourly
from .features import HORIZON, make_features
from .models import BASELINES, candidates, score

RESULTS = ROOT / "results"
TEST_START = pd.Timestamp("2014-01-01", tz=LOCAL_ZONE)


def cross_validate(features, target):
    """Average MAE over four folds. Each fold trains only on earlier hours."""
    folds = TimeSeriesSplit(n_splits=4, gap=HORIZON)
    errors = {}
    for name, model in candidates().items():
        maes = []
        for train, check in folds.split(features):
            model.fit(features.iloc[train], target.iloc[train])
            maes.append(score(target.iloc[check], model.predict(features.iloc[check]))["MAE"])
        errors[name] = float(np.mean(maes))
    return {name: round(mae, 2) for name, mae in errors.items()}


def run():
    hourly = load_hourly()
    features = make_features(hourly)
    target = hourly.loc[features.index, "Demand"]
    # Training targets stop a day early: later ones are unknown at the first forecast.
    train = features.index < TEST_START - pd.Timedelta(hours=HORIZON)
    test = features.index >= TEST_START

    validation = cross_validate(features[train], target[train])
    chosen = min(validation, key=validation.get)

    predictions = pd.DataFrame({"Actual": target[test]})
    for name, column in BASELINES.items():
        predictions[name] = features.loc[test, column]
    for name, model in candidates().items():
        model.fit(features[train], target[train])
        predictions[name] = model.predict(features[test])
        if name == chosen:
            chosen_model = model

    metrics = {
        "train_hours": int(train.sum()),
        "test_hours": int(test.sum()),
        "chosen_model": chosen,
        "validation_mae": validation,
        "test": {
            name: score(predictions["Actual"], predictions[name])
            for name in predictions.columns.drop("Actual")
        },
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    predictions.round(1).to_csv(RESULTS / "predictions.csv")
    joblib.dump(chosen_model, RESULTS / "model.joblib")
    return metrics


def main():
    metrics = run()
    print(f"Trained on {metrics['train_hours']:,} hours, tested on {metrics['test_hours']:,}.")
    print("\nAverage validation MAE (MW), used to choose the model")
    for name, mae in metrics["validation_mae"].items():
        print(f"  {name:<20} {mae:6.1f}")
    print(f"\nChosen: {metrics['chosen_model']}\n\n2014 test results")
    print(pd.DataFrame(metrics["test"]).T.round(1).to_string())


if __name__ == "__main__":
    main()
