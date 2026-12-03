import numpy as np
import pandas as pd
import pytest

import f8_dinesafe as f8
from conftest import FEAT


def frames():
    op = pd.DataFrame({"rid": [0, 1], "licence_no": ["A", "B"],
                       "opening_date": pd.to_datetime(["2015-06-01", "2012-01-01"]),
                       "building_key": ["AP1", "AP9"], "x_2952": [0.0, 1000.0], "y_2952": [0.0, 0.0]})
    ds = pd.DataFrame({
        "building_key": ["AP1"] * 6 + ["TXT:1010 FOO ST", "TXT:FAR"],
        "inspection_date": pd.to_datetime(["2011-01-01", "2012-07-01", "2014-01-01", "2015-05-31",
                                           "2015-06-01", "2016-01-01", "2011-06-01", "2011-06-01"]),
        "x_2952": [0, 0, 0, 0, 0, 0, 1010, 5000.0], "y_2952": [0.0] * 8,
    })
    return op, ds


def test_counts_and_windows():
    op, ds = frames()
    links = f8.match_keys(op, ds)
    out, prior = f8.count_prior(op, ds, links)
    a = out.set_index("rid").loc[0]
    assert a["n_insp_prior3y"] == 3   # 2012-07, 2014-01, 2015-05-31 (not 2011-01; not on/after d)
    assert a["n_insp_prior5y"] == 4
    assert a["any_insp_prior"] == 1 and a["dinesafe_matched"] == 1
    b = out.set_index("rid").loc[1]  # unmatched DineSafe address 10 m away -> coordinate match
    assert b["any_insp_prior"] == 1 and b["n_insp_prior3y"] == 1


def test_as_of_rule():
    op, ds = frames()
    out, prior = f8.count_prior(op, ds, f8.match_keys(op, ds))
    assert (prior["inspection_date"] < prior["opening_date"]).all()


def test_far_points_not_matched():
    op, ds = frames()
    links = f8.match_keys(op, ds)
    assert "TXT:FAR" not in set(links["ds_key"])


@pytest.mark.skipif(not (FEAT / "f8_dinesafe.csv").exists(), reason="run f8 first")
def test_output():
    op = pd.read_csv(FEAT / "f0_openings.csv")
    out = pd.read_csv(FEAT / "f8_dinesafe.csv")
    assert list(out.columns) == f8.OUT_COLS and len(out) == len(op)
    assert (out["n_insp_prior3y"] <= out["n_insp_prior5y"]).all()
    assert ((out["n_insp_prior5y"] > 0) <= (out["any_insp_prior"] == 1)).all()
    assert (out["any_insp_prior"] <= out["dinesafe_matched"]).all()
