"""Project-wide constants: region, grid resolution, date splits, paths."""

from __future__ import annotations

import datetime as dt
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CUBE_DIR = DATA_DIR / "cube"


@dataclass(frozen=True)
class Region:
    name: str
    lon_min: float
    lon_max: float
    lat_min: float
    lat_max: float
    res: float  # degrees


REGION = Region(
    "sumatra_kalimantan", lon_min=95.0, lon_max=119.5, lat_min=-6.5, lat_max=6.5, res=0.1
)

# geoBoundaries ADM1 names (English) of the 15 provinces on Sumatra, Kalimantan and nearby islands.
PROVINCES = (
    "Aceh",
    "North Sumatra",
    "West Sumatra",
    "Riau",
    "Riau Islands",
    "Jambi",
    "Bengkulu",
    "South Sumatra",
    "Bangka-Belitung Islands",
    "Lampung",
    "West Kalimantan",
    "Central Kalimantan",
    "South Kalimantan",
    "East Kalimantan",
    "North Kalimantan",
)

# VIIRS S-NPP science-quality data starts 2012-01-20.
FIRST_DAY = dt.date(2012, 1, 20)
SPLITS = {
    "train": (FIRST_DAY, dt.date(2020, 12, 31)),
    "val": (dt.date(2021, 1, 1), dt.date(2022, 12, 31)),
    "test": (dt.date(2023, 1, 1), dt.date(2026, 12, 31)),
}

# Another sensor's fire record (e.g. NOAA-20) can stand in for S-NPP: TITIKAPI_FIRE_ARRAYS points at
# a folder with fire_on / fire_count / frp_log / days_since .npy files on the same time axis, and
# TITIKAPI_TRAIN_START / TITIKAPI_DATA_END clamp the splits to the days that sensor covers.
FIRE_ARRAYS = os.environ.get("TITIKAPI_FIRE_ARRAYS")
# weather for the 7 days ahead as extra inputs: "" (off), "era5" (the observed weather: "perfect
# prognosis", for training) or a directory with real IFS forecasts (ifs_future.npy, ifs_dates.npy)
FUTURE_WEATHER = os.environ.get("TITIKAPI_FUTURE_WEATHER", "")
if os.environ.get("TITIKAPI_TEST_RANGE"):  # "YYYY-MM-DD:YYYY-MM-DD", e.g. the IFS archive period
    _a, _b = (dt.date.fromisoformat(x) for x in os.environ["TITIKAPI_TEST_RANGE"].split(":"))
    SPLITS["test"] = (max(_a, SPLITS["test"][0]), min(_b, SPLITS["test"][1]))
if os.environ.get("TITIKAPI_TRAIN_START"):
    _s = dt.date.fromisoformat(os.environ["TITIKAPI_TRAIN_START"])
    SPLITS["train"] = (max(_s, SPLITS["train"][0]), SPLITS["train"][1])
if os.environ.get("TITIKAPI_DATA_END"):
    _e = dt.date.fromisoformat(os.environ["TITIKAPI_DATA_END"])
    SPLITS = {k: (a, min(b, _e)) for k, (a, b) in SPLITS.items()}

LEAD_DAYS = 7  # forecast horizon (days ahead)
FIRE_HISTORY_DAYS = 14  # past days of fire activity fed to the model
