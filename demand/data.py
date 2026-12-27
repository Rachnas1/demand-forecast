"""Download the dataset, check it, and convert it to hourly values."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_FILE = ROOT / "data" / "vic_electricity.csv"
LOCAL_ZONE = "Australia/Melbourne"

# Both the version and the checksum are fixed, so every run uses the same data.
COMMIT = "2d8c0caa66323a6cc276717b82d9bf4b8fe9cdd3"
URL = f"https://raw.githubusercontent.com/skforecast/skforecast-datasets/{COMMIT}/data/vic_electricity.csv"
SHA256 = "6fa81bc3552f8822e984900f727584b82b3f10f41d78a1a0cdda2879a29a122e"


def download():
    if not RAW_FILE.exists():
        with urlopen(URL, timeout=60) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != SHA256:
            raise ValueError("The downloaded file is not the expected version.")
        RAW_FILE.parent.mkdir(exist_ok=True)
        RAW_FILE.write_bytes(content)
    return RAW_FILE


def to_hourly(raw):
    """Average the half-hourly readings. Times stay in UTC, which has no clock changes."""
    return raw.resample("1h").agg({"Demand": "mean", "Temperature": "mean", "Holiday": "max"})


def load_hourly():
    raw = pd.read_csv(download(), parse_dates=["Time"], index_col="Time")
    hourly = to_hourly(raw)
    if hourly.isna().any().any():
        raise ValueError("The hourly data has gaps.")
    return hourly
