"""Build model inputs from values known 24 hours before the target hour."""
import numpy as np
import pandas as pd

from .data import LOCAL_ZONE

HORIZON = 24


def make_features(hourly):
    local = hourly.index.tz_convert(LOCAL_ZONE)
    known = hourly["Demand"].shift(HORIZON)
    angle = 2 * np.pi * local.dayofyear / 365.25
    features = pd.DataFrame(
        {
            "hour": local.hour,
            "weekday": local.day_of_week,
            "season_sin": np.sin(angle),
            "season_cos": np.cos(angle),
            # The calendar is known in advance, so this is the target day's holiday.
            "holiday": hourly["Holiday"].astype(int),
            "demand_1d_ago": known,
            "demand_2d_ago": known.shift(24),
            "demand_7d_ago": known.shift(144),
            "mean_last_day": known.rolling(24).mean(),
            "mean_last_week": known.rolling(168).mean(),
            "temperature_1d_ago": hourly["Temperature"].shift(HORIZON),
        },
        index=hourly.index,
    )
    return features.dropna()
