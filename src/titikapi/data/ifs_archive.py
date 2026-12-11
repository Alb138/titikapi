"""Archived ECMWF IFS forecasts -> forecast-week weather inputs, for an honest test.

The future-weather models train on the weather that actually happened in the 7 days after each
issue day ("perfect prognosis", ERA5). Live they get a forecast, which is wrong in ways ERA5 is
not, so they are tested on the real 00 UTC IFS forecasts that were available on each issue day
(open data at 0.25 deg, archived since 2024-02-29), processed exactly as the live job does:
instantaneous fields at 06 UTC (13:00 WIB) of each day and rain over the 24 h ending then.
"""

from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from titikapi.config import LEAD_DAYS
from titikapi.data.features import relative_humidity
from titikapi.models.dataset import FUTURE_VARS, LOG_WEATHER

FIRST_DAY = "2024-03-06"  # first 0.25 deg open-data run with 2 m dewpoint (from 2024-02-29 without)
STEPS = [6 + 24 * k for k in range(LEAD_DAYS + 1)]  # 06 UTC of the issue day .. day 7
PARAMS = ["2t", "2d", "10u", "10v", "tp"]
SOURCES = ("google", "aws")


def fetch(day: pd.Timestamp, workdir: Path, sources=SOURCES) -> Path | None:
    """One day's 00 UTC run (the fields and steps needed only); None if no mirror has it."""
    from ecmwf.opendata import Client

    path = workdir / f"ifs_{day.date()}.grib2"
    if path.exists():
        return path
    tmp = path.with_suffix(".part")
    for source in sources:
        try:
            Client(source=source, model="ifs", resol="0p25", maximum_retries=3, retry_after=20)\
                .retrieve(target=str(tmp), date=str(day.date()), time=0, type="fc",
                          step=STEPS, param=PARAMS)  # fmt: skip
            tmp.replace(path)
            return path
        except Exception as e:
            print(f"{day.date()} {source}: {str(e)[:100]}", flush=True)
    return None


def features(path: Path, lat: np.ndarray, lon: np.ndarray, stats: dict) -> np.ndarray:
    """(LEAD_DAYS * len(FUTURE_VARS), lat, lon) float16, lead-major, standardised exactly like
    the day-t weather inputs (dataset.standardize_weather)."""
    import cfgrib

    parts = cfgrib.open_datasets(str(path), backend_kwargs={"indexpath": ""})
    f = {}
    for p in parts:
        for v in p.data_vars:
            da = p[v].sel(latitude=lat, longitude=lon, method="nearest")
            f[v] = da.assign_coords(step=(da["step"].values // np.timedelta64(1, "h")).astype(int))
    out = []
    for k in range(1, LEAD_DAYS + 1):
        s = STEPS[k]
        t2m = f["t2m"].sel(step=s).values - 273.15
        d2m = f["d2m"].sel(step=s).values - 273.15
        raw = {
            "t2m": t2m,
            "rh": relative_humidity(t2m, d2m),
            "wind": np.hypot(f["u10"].sel(step=s).values, f["v10"].sel(step=s).values) * 3.6,
            "pr": np.maximum((f["tp"].sel(step=s).values - f["tp"].sel(step=s - 24).values), 0)
            * 1000,
        }
        for v in FUTURE_VARS:
            a = raw[v].astype(np.float32)
            if v in LOG_WEATHER:
                a = np.log1p(a)
            mu, sd = stats[v]
            out.append((a - mu) / sd)
    return np.stack(out).astype(np.float16)


def forecast_week(day, lat, lon, stats: dict, workdir: Path) -> np.ndarray:
    """The live job's forecast-week inputs: the issue day's 00 UTC run, as `features`."""
    from titikapi.live.state import IFS_SOURCES

    workdir.mkdir(parents=True, exist_ok=True)
    path = fetch(pd.Timestamp(day), workdir, IFS_SOURCES)
    if path is None:
        raise RuntimeError(f"no IFS forecast issued {pd.Timestamp(day).date()} on any mirror")
    try:
        return features(path, lat, lon, stats)
    finally:
        path.unlink(missing_ok=True)


def build(start, end, arrays: Path, out: Path, workdir: Path, workers: int = 12) -> None:
    """Write out/ifs_future.npy (D, C, lat, lon) and out/ifs_dates.npy for every day in
    [start, end]. A day whose run is missing from the archive gets the previous run, shifted
    by a day (lead k <- lead k+1, lead 7 repeated), which was also available on that day."""
    lat, lon = np.load(arrays / "weather_lat.npy"), np.load(arrays / "weather_lon.npy")
    stats = json.loads((arrays / "stats.json").read_text())
    days = pd.date_range(max(pd.Timestamp(start), pd.Timestamp(FIRST_DAY)), end, freq="D")
    workdir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    n_vars = len(FUTURE_VARS)
    result = np.zeros((len(days), LEAD_DAYS * n_vars, len(lat), len(lon)), np.float16)
    ok = np.zeros(len(days), bool)
    chunk = 4 * workers  # bounds the GRIB files waiting on disk (~32 MB each)
    with ThreadPoolExecutor(workers) as pool:
        for c in range(0, len(days), chunk):
            paths = list(pool.map(lambda d: fetch(d, workdir), days[c : c + chunk]))
            for i, path in enumerate(paths, start=c):
                if path is None:
                    continue
                try:
                    result[i] = features(path, lat, lon, stats)
                    ok[i] = True
                except Exception as e:
                    if not ok.any():  # a processing bug, not one bad file: stop now
                        raise
                    print(f"{days[i].date()}: unreadable ({str(e)[:100]})", flush=True)
                path.unlink(missing_ok=True)
            print(f"{days[i].date()}: {ok[: i + 1].sum()}/{i + 1} days", flush=True)
    filled = []
    for i in np.flatnonzero(~ok):
        if i == 0 or not (ok[i - 1] or days[i - 1] in filled):
            raise RuntimeError(f"no IFS forecast for {days[i].date()} or the day before")
        prev = result[i - 1].reshape(LEAD_DAYS, n_vars, len(lat), len(lon))
        result[i] = np.concatenate([prev[1:], prev[-1:]]).reshape(result[i].shape)
        filled.append(days[i])
    np.save(out / "ifs_future.npy", result)
    np.save(out / "ifs_dates.npy", days.values)
    (out / "filled_days.txt").write_text("\n".join(str(d.date()) for d in filled))
    print(f"IFS forecasts {days[0].date()}..{days[-1].date()}: {len(days)} days, "
          f"{len(filled)} filled from the previous run", flush=True)  # fmt: skip
    shutil.rmtree(workdir, ignore_errors=True)
