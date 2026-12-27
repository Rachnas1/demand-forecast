import numpy as np
import pandas as pd
import pytest

from demand.data import to_hourly
from demand.features import make_features
from demand.models import candidates, score


@pytest.fixture
def hourly():
    index = pd.date_range("2013-01-01", periods=600, freq="1h", tz="UTC")
    return pd.DataFrame(
        {"Demand": np.arange(600.0) + 1000, "Temperature": np.arange(600.0), "Holiday": False},
        index=index,
    )


def test_half_hours_are_averaged():
    index = pd.date_range("2013-01-01", periods=2, freq="30min", tz="UTC")
    raw = pd.DataFrame({"Demand": [10, 20], "Temperature": [1, 3], "Holiday": [False, True]}, index=index)
    row = to_hourly(raw).iloc[0]
    assert (row["Demand"], row["Temperature"], row["Holiday"]) == (15, 2, True)


def test_lags_point_to_the_right_hour(hourly):
    when = hourly.index[500]
    row = make_features(hourly).loc[when]
    assert row["demand_1d_ago"] == 1476
    assert row["demand_2d_ago"] == 1452
    assert row["demand_7d_ago"] == 1332


def test_no_value_from_the_last_24_hours_is_used(hourly):
    when = hourly.index[500]
    before = make_features(hourly).loc[when]
    hourly.iloc[477:, :2] = 99999
    pd.testing.assert_series_equal(before, make_features(hourly).loc[when])


def test_scores_match_hand_calculation():
    result = score([100, 200], [103, 196])
    assert result["MAE"] == pytest.approx(3.5)
    assert result["RMSE"] == pytest.approx(3.536)
    assert result["MAPE"] == pytest.approx(2.5)


@pytest.mark.parametrize("name", candidates())
def test_every_model_trains_and_predicts(name, hourly):
    features = make_features(hourly)
    model = candidates()[name].fit(features, hourly.loc[features.index, "Demand"])
    assert np.isfinite(model.predict(features[:5])).all()
