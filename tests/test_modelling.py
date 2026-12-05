"""Checks for modelling/hazard.py that do not need the built data."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modelling"))
import hazard as hz  # noqa: E402


def frame(closed, time_h, risk):
    return pd.DataFrame({"closed": closed, "time_h": time_h, "risk": risk})


def test_cindex_perfect_and_reversed_ranking():
    # two exits in year 1, two survivors: the model ranks the exits first -> 1.0; reversed -> 0.0
    closed, time = [1, 1, 0, 0], [1, 1, 1, 1]
    assert hz.score(frame(closed, time, [0.9, 0.8, 0.2, 0.1]))["cindex"] == 1.0
    assert hz.score(frame(closed, time, [0.1, 0.2, 0.8, 0.9]))["cindex"] == 0.0


def test_cindex_constant_risk_is_a_coin_flip():
    assert hz.score(frame([1, 0, 1, 0], [1, 1, 2, 2], [0.3] * 4))["cindex"] == 0.5


def test_brier_and_rates():
    s = hz.score(frame([1, 0], [1, 1], [0.75, 0.25]))
    assert np.isclose(s["brier"], 0.0625)
    assert s["observed_rate"] == 0.5 and s["predicted_rate"] == 0.5


def test_calibration_table_bins_and_means():
    f = frame([0, 0, 1, 1], [1] * 4, [0.1, 0.2, 0.7, 0.9])
    t = hz.calibration_table(f, bins=2)
    assert t["n"].tolist() == [2, 2]
    assert np.allclose(t["predicted"], [0.15, 0.8]) and t["observed"].tolist() == [0, 1]


def test_morans_i_detects_clustering():
    # 6 areas in a line; high values on the left, low on the right -> positive spatial autocorrelation
    W = np.zeros((6, 6))
    for i in range(5):
        W[i, i + 1] = W[i + 1, i] = 1
    stat, p = hz.morans_i(np.array([5, 4, 3, -3, -4, -5]), W, n_perm=199)
    assert stat > 0.4 and p < 0.05


def test_fast_cindex_matches_sksurv():
    from sksurv.metrics import concordance_index_censored
    rng = np.random.default_rng(610)
    for n, k in [(50, 1), (400, 2), (1000, 4)]:
        time = rng.integers(1, k + 1, n)
        closed = rng.random(n) < 0.4
        risk = np.round(rng.random(n), 2)                 # rounding creates tied risks on purpose
        ref = concordance_index_censored(closed, time, risk)[0]
        assert np.isclose(hz.cindex(closed, time, risk), ref, atol=1e-12)
