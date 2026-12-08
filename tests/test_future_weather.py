"""Forecast-week weather inputs: right days, right order, and never observed weather on days
that must use a real forecast."""

import numpy as np
import pandas as pd
import pytest

from titikapi import config
from titikapi.models import dataset
from titikapi.models.dataset import FUTURE_VARS, WEATHER_VARS, weather_input


class _A:  # the parts of Arrays weather_input reads
    def __init__(self, T=30, C=len(WEATHER_VARS)):
        self.time = pd.date_range("2024-01-01", periods=T)
        self.weather = np.random.default_rng(0).normal(size=(T, C, 3, 4)).astype(np.float16)


def test_off_returns_day_t_weather(monkeypatch):
    monkeypatch.setattr(config, "FUTURE_WEATHER", "")
    a = _A()
    assert np.array_equal(weather_input(a, 5), a.weather[5].astype(np.float32))


def test_era5_appends_days_t1_to_t7_lead_major(monkeypatch):
    monkeypatch.setattr(config, "FUTURE_WEATHER", "era5")
    a, t = _A(), 10
    w = weather_input(a, t)
    C, n = len(WEATHER_VARS), len(FUTURE_VARS)
    assert w.shape == (C + 7 * n, 3, 4) and dataset.future_channels() == 7 * n
    for k in range(1, 8):
        for j, v in enumerate(FUTURE_VARS):
            got = w[C + (k - 1) * n + j]
            assert np.array_equal(got, a.weather[t + k, WEATHER_VARS.index(v)].astype(np.float32))


def test_ifs_mode_uses_forecasts_and_refuses_observed_weather(monkeypatch, tmp_path):
    a = _A()
    dates = a.time[15:20]
    fut = np.full((len(dates), 28, 3, 4), 7.0, np.float16)
    np.save(tmp_path / "ifs_future.npy", fut)
    np.save(tmp_path / "ifs_dates.npy", dates.values)
    monkeypatch.setattr(config, "FUTURE_WEATHER", str(tmp_path))
    monkeypatch.setitem(config.SPLITS, "test", (a.time[25].date(), a.time[-1].date()))
    C = len(WEATHER_VARS)
    assert (weather_input(a, 16)[C:] == 7).all()  # a real forecast
    assert not (weather_input(a, 5)[C:] == 7).all()  # before the archive: observed (training)
    with pytest.raises(KeyError):
        weather_input(a, 22)  # after the archive starts, a missing forecast is an error
    monkeypatch.setitem(config.SPLITS, "test", (a.time[3].date(), a.time[-1].date()))
    with pytest.raises(KeyError):
        weather_input(a, 5)  # a test day is never given observed weather
