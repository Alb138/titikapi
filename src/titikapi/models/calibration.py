"""Rolling (season-aware) recalibration.

The static Platt scaling is fitted once on 2021-22, two wet years, so in an extreme fire season
the probabilities run low. Rolling recalibration refits a and b in p = sigmoid(a * logit + b) every
day, on the forecasts of the last `window` days whose target day has already been observed, so it
follows the season. It never looks ahead: for lead L at issue day d it uses issue days
d - L - window + 1 .. d - L only.

Each day's forecasts are summarised as a histogram over logit bins (cells and fires per bin), so a
refit is a weighted 2-parameter logistic regression on ~200 points.
"""

from __future__ import annotations

import numpy as np

EDGES = np.linspace(-14.0, 6.0, 201)
CENTERS = (EDGES[:-1] + EDGES[1:]) / 2
MIN_FIRES = 50  # below this, keep the static calibration
MIN_DAYS = 14  # settled issue days needed before refitting (a few days are weather-dominated)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def histograms(p: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """p, y: (D, L, N) probabilities and outcomes -> cells and fires per logit bin, (D, L, B).
    Works one day at a time, so p can be a float16 memmap."""
    D, L, _ = p.shape
    n = np.zeros((D, L, len(CENTERS)))
    f = np.zeros_like(n)
    for d in range(D):
        for lead in range(L):
            k = np.clip(np.digitize(logit(p[d, lead]), EDGES) - 1, 0, len(CENTERS) - 1)
            n[d, lead] = np.bincount(k, minlength=len(CENTERS))
            f[d, lead] = np.bincount(k, weights=y[d, lead], minlength=len(CENTERS))
    return n, f


def fit(n: np.ndarray, f: np.ndarray, iters: int = 25) -> tuple[float, float]:
    """Weighted logistic regression of fire rate on bin-centre logit (Newton's method)."""
    keep = n > 0
    x, w, r = CENTERS[keep], n[keep], f[keep] / n[keep]
    a, b = 1.0, 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(a * x + b)))
        g = np.array([np.sum(w * (p - r) * x), np.sum(w * (p - r))])
        s = w * p * (1 - p)
        h = np.array([[np.sum(s * x * x), np.sum(s * x)], [np.sum(s * x), np.sum(s)]])
        step = np.linalg.solve(h + 1e-9 * np.eye(2), g)
        a, b = a - step[0], b - step[1]
        if np.abs(step).max() < 1e-8:
            break
    return float(a), float(b)


def rolling_params(n: np.ndarray, f: np.ndarray, window: int) -> np.ndarray:
    """(D, L, 2) parameters per issue day and lead; NaN where too few fires to refit."""
    D, L, _ = n.shape
    out = np.full((D, L, 2), np.nan)
    for lead in range(1, L + 1):
        cn, cf = np.cumsum(n[:, lead - 1], 0), np.cumsum(f[:, lead - 1], 0)
        for d in range(D):
            hi = d - lead  # last issue day whose target (hi + lead = d) is already observed
            lo = hi - window
            if hi < 0:
                continue
            wn = cn[hi] - (cn[lo] if lo >= 0 else 0)
            wf = cf[hi] - (cf[lo] if lo >= 0 else 0)
            if wf.sum() >= MIN_FIRES and hi + 1 - max(lo + 1, 0) >= min(MIN_DAYS, window):
                out[d, lead - 1] = fit(wn, wf)
    return out


def apply(p: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Recalibrate (D, L, N) probabilities; days/leads without parameters keep p."""
    z = logit(p)
    a, b = params[..., 0:1], params[..., 1:2]
    q = 1 / (1 + np.exp(-(a * z + b)))
    return np.where(np.isnan(a), p, q).astype(np.float32)
