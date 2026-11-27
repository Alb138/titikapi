"""Persistent heat sources: gas flares, refineries, coal mines, volcanoes.

Vegetation fires come and go with the dry season; an industrial heat source shows up at the same
spot in month after month, year after year, including the rainy season. FIRMS flags many of these
(type 2) but not all: burning coal seams and some flares are labelled as vegetation fires. A ~550 m
location with detections in at least MIN_MONTHS different calendar months and MIN_YEAR_MONTHS
different year-months is treated as persistent; an 11 km cell where such locations produce most of
the detections is an industrial cell, which the forecast leaves out.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from titikapi.grid import Grid

BIN_DEG = 0.005
MIN_MONTHS = 9
MIN_YEAR_MONTHS = 24
MIN_SHARE = 0.5
MIN_PERSISTENT = 50


def _bins(lat: pd.Series, lon: pd.Series) -> pd.Series:
    return (
        np.round(lat / BIN_DEG).astype(int).astype(str)
        + "_"
        + np.round(lon / BIN_DEG).astype(int).astype(str)
    )


def persistent_sources(det: pd.DataFrame) -> pd.DataFrame:
    """det: latitude, longitude, acq_date (YYYY-MM-DD). Returns one row per persistent location
    (lat, lon, detections)."""
    d = det.assign(
        bin=_bins(det["latitude"], det["longitude"]),
        month=det["acq_date"].str[5:7],
        ym=det["acq_date"].str[:7],
    )
    b = d.groupby("bin").agg(
        lat=("latitude", "mean"),
        lon=("longitude", "mean"),
        detections=("month", "size"),
        months=("month", "nunique"),
        year_months=("ym", "nunique"),
    )
    keep = (b["months"] >= MIN_MONTHS) & (b["year_months"] >= MIN_YEAR_MONTHS)
    return b.loc[keep, ["lat", "lon", "detections"]].reset_index(drop=True)


def persistent_from_archives() -> pd.DataFrame:
    """Persistent sources from every science-quality FIRMS file on disk (all satellites)."""
    from titikapi.config import RAW_DIR

    files = sorted((RAW_DIR / "firms").glob("viirs-*_Indonesia.csv"))
    files += sorted((RAW_DIR / "firms" / "api").glob("VIIRS_*_SP_*.csv"))
    cols = ["longitude", "latitude", "acq_date", "confidence"]
    sp = pd.concat([pd.read_csv(f, usecols=cols, dtype={"confidence": str}) for f in files])
    sp = sp[sp["confidence"].str.lower().isin({"n", "h"})]
    return persistent_sources(sp)


def industrial_cells(det: pd.DataFrame, sources: pd.DataFrame, mask: np.ndarray) -> np.ndarray:
    """(N land cells,) bool: cells where persistent sources produce most of the detections."""
    grid = Grid()
    idx = -np.ones(mask.shape, int)
    idx[mask] = np.arange(mask.sum())
    rows, cols = grid.point_to_cell(det["longitude"].to_numpy(), det["latitude"].to_numpy())
    inside = rows >= 0
    cell = idx[rows[inside], cols[inside]]
    persistent = (
        _bins(det["latitude"], det["longitude"])
        .isin(_bins(sources["lat"], sources["lon"]))
        .to_numpy()[inside]
    )
    land = cell >= 0
    n = np.bincount(cell[land], minlength=mask.sum())
    p = np.bincount(cell[land], weights=persistent[land], minlength=mask.sum())
    share = np.divide(p, n, out=np.zeros_like(p), where=n > 0)
    return (share >= MIN_SHARE) & (p >= MIN_PERSISTENT)
