"""Forecast-week weather inputs: right days, right order, and never observed weather on days
that must use a real forecast."""

import numpy as np
import pandas as pd
import pytest

from titikapi import config
from titikapi.models import dataset
from titikapi.models.dataset import FUTURE_VARS, WEATHER_VARS, weather_input


N_WEATHER = len(WEATHER_VARS)


class _A:  # the parts of Arrays weather_input reads
    def __init__(self, T=30, C=N_WEATHER):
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


def test_live_models_take_the_forecast_week_whatever_the_env_says(monkeypatch):
    """The live job never sets TITIKAPI_FUTURE_WEATHER: the bundle says how many channels."""
    import dataclasses
    import types

    import torch
    from test_model_inputs import _arrays

    from titikapi.models import lgbm, train
    from titikapi.models.dataset import STATIC_VARS

    monkeypatch.setattr(config, "FUTURE_WEATHER", "")
    rng = np.random.default_rng(1)
    a = _arrays(ny=13, nx=21)
    a = dataclasses.replace(
        a,
        static=rng.standard_normal((len(STATIC_VARS), 13, 21)).astype(np.float32),
        weather=rng.standard_normal((len(a.time), len(WEATHER_VARS), 4, 5)).astype(np.float16),
    )
    grid = types.SimpleNamespace(
        lats=np.linspace(0.9, -0.4, 13), lons=np.linspace(100.1, 101.9, 21)
    )
    monkeypatch.setattr(train, "Grid", lambda: grid)
    monkeypatch.setattr(lgbm, "Grid", lambda: grid)
    n = len(lgbm.FUTURE_FEATURES)
    net = train.build_model(a, train.TrainConfig(base=8), future=n).eval()
    x = dataset.grid_inputs(a, 20)[None]
    w = np.asarray(a.weather[20], np.float32)
    w = np.concatenate([w, np.zeros((n, *w.shape[1:]), np.float32)])[None]
    with torch.no_grad():
        assert net(torch.from_numpy(x), torch.from_numpy(w)).shape[1] == 7
    assert lgbm.FeatureBuilder(a).from_inputs(x[0], w[0]).shape[1] == len(lgbm.FEATURES) + n
