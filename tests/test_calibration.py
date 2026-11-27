"""Rolling recalibration: recovers a known miscalibration and never uses unobserved targets."""

import numpy as np

from titikapi.models.calibration import apply, histograms, rolling_params


def test_rolling_recalibration_fixes_a_shift_without_looking_ahead():
    rng = np.random.default_rng(0)
    D, L, N = 40, 2, 4000
    z = rng.normal(-4, 1.5, (D, L, N))
    true = 1 / (1 + np.exp(-(z + 1.0)))  # reality is 1 logit higher than the forecast
    y = rng.random((D, L, N)) < true
    p = 1 / (1 + np.exp(-z))
    n, f = histograms(p, y)
    params = rolling_params(n, f, window=10)
    assert np.isnan(params[0, 0]).all() and np.isnan(params[1, 1]).all()  # nothing observed yet
    assert abs(params[30, 0, 1] - 1.0) < 0.3 and abs(params[30, 0, 0] - 1.0) < 0.2
    q = apply(p, params)
    err_before = abs(p[20:].mean() - y[20:].mean())
    err_after = abs(q[20:].mean() - y[20:].mean())
    assert err_after < err_before / 3
    # changing a future outcome must not change today's parameters
    y2 = y.copy()
    y2[25] = ~y2[25]
    n2, f2 = histograms(p, y2)
    assert np.allclose(rolling_params(n2, f2, 10)[25], params[25], equal_nan=True)
