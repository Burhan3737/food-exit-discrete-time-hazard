import numpy as np
import pandas as pd
import pytest

import f9_f10_census as f9
import f11_station as f11
from conftest import FEAT

T = pd.Timestamp


# --- F9/F10: census year (as-of rule) ------------------------------------------------------
@pytest.mark.parametrize("day, year", [
    ("2010-01-01", 2006),
    ("2011-05-09", 2006),
    ("2011-05-10", 2006),   # opening exactly on Census Day: that census is not yet "before" it
    ("2011-05-11", 2011),
    ("2016-05-10", 2011),
    ("2016-05-11", 2016),
    ("2019-12-31", 2016),
])
def test_census_year_for(day, year):
    assert f9.census_year_for(T(day)) == year


def test_census_year_none_before_first_census():
    assert np.isnan(f9.census_year_for(T("2006-05-16")))
    assert np.isnan(f9.census_year_for(pd.NaT))


def test_census_year_rule_is_a_parameter():
    release = {2006: T("2008-05-01"), 2011: T("2013-09-11"), 2016: T("2017-09-13")}
    assert f9.census_year_for(T("2017-01-01"), asof=release) == 2011
    assert f9.census_year_for(T("2017-01-01")) == 2016


# --- F10: bracket median -------------------------------------------------------------------
LABELS = (["Under $10,000"] + [f"${lo:,} to ${lo + 9999:,}" for lo in range(10000, 100000, 10000)]
          + ["$100,000 and over"])


def test_bracket_bounds():
    b = [f9.bracket_bounds(s) for s in LABELS]
    assert b[0] == (0, 10000) and b[1] == (10000, 20000) and b[9] == (90000, 100000)
    assert b[-1] == (100000, None)
    assert all(x[0] == y[1] for y, x in zip(b, b[1:]))   # contiguous


def test_median_worked_example():
    counts = [700, 1175, 980, 1110, 935, 1005, 750, 680, 500, 390, 2105]
    med, top = f9.median_from_brackets(counts, [f9.bracket_bounds(s) for s in LABELS])
    # total 10,330, half 5,165; 4,900 below $50k; 50,000 + 265 / 1,005 * 10,000
    assert not top
    assert med == pytest.approx(52636.8, abs=0.5)


def test_median_top_coded():
    counts = [10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 500]
    med, top = f9.median_from_brackets(counts, [f9.bracket_bounds(s) for s in LABELS])
    assert top and med == 100000.0


def test_to_num_handles_separators():
    assert f9.to_num(pd.Series(["1,234", "56%", " 7 ", "x"])).tolist()[:3] == [1234, 56, 7]
    assert np.isnan(f9.to_num(pd.Series(["x"])).iloc[0])


def test_compute_joins_on_f7_neighbourhood():
    census = pd.DataFrame({"nbhd_id": [1, 1, 2, 2], "census_year": [2011, 2016, 2011, 2016],
                           "pop_density": [100.0, 110.0, 200.0, 210.0], "income_rank": [1, 2, 2, 1],
                           "income_pctile": [1 / 140, 2 / 140, 2 / 140, 1 / 140],
                           "renter_share": [0.1, 0.2, 0.3, 0.4]})
    op = pd.DataFrame({"licence_no": ["a", "b", "c"],
                       "opening_date": pd.to_datetime(["2012-01-01", "2017-01-01", "2017-01-01"])})
    f7 = op.assign(nbhd140_id=[1, 2, np.nan])
    out = f9.compute(op, f7, census).set_index("licence_no")
    assert out.loc["a", "census_year"] == 2011 and out.loc["a", "pop_density"] == 100.0
    assert out.loc["b", "census_year"] == 2016 and out.loc["b", "renter_share"] == 0.4
    assert out.loc["c", "census_year"] == 2016
    assert out.loc["c", ["pop_density", "income_rank", "income_pctile", "renter_share"]].isna().all()


# --- F11: station eligibility --------------------------------------------------------------
STATIONS = pd.DataFrame({
    "station": ["OLD", "NEW", "CLOSED"],
    "x_m": [0.0, 100.0, 50.0], "y_m": [1000.0, 0.0, 0.0],
    "open_from": pd.to_datetime(["2002-11-22", "2017-12-17", "2002-11-22"]),
    "open_until": pd.to_datetime([None, None, "2023-07-24"]),
})


def test_station_open_bounds():
    days = pd.to_datetime(["2017-12-16", "2017-12-17", "2023-07-23", "2023-07-24"])
    m = f11.station_open(STATIONS, days)
    assert m[:, 0].all()                                       # OLD always open
    assert m[:, 1].tolist() == [False, True, True, True]       # NEW from its first service day
    assert m[:, 2].tolist() == [True, True, True, False]       # CLOSED not on its closing day


def test_nearest_open_station_skips_unopened_and_closed():
    days = pd.to_datetime(["2015-01-01", "2018-01-01", "2024-01-01"])
    r = f11.nearest_open_station([100.0] * 3, [0.0] * 3, days, STATIONS)
    assert r["nearest_station"].tolist() == ["CLOSED", "NEW", "NEW"]
    assert r["dist_station_m"].tolist() == pytest.approx([50.0, 0.0, 0.0])


def test_compute_without_coordinates():
    op = pd.DataFrame({"licence_no": ["a", "b", "c"], "opening_date": pd.to_datetime(["2015-01-01"] * 3),
                       "x_2952": [50.0, np.nan, 0.0], "y_2952": [400.0, np.nan, 990.0]})
    out = f11.compute(op, STATIONS).set_index("licence_no")
    assert list(out.reset_index().columns) == f11.OUT_COLS
    assert out.loc["a", "dist_station_m"] == pytest.approx(400.0)
    assert out.loc["a", "station_within_500m"] == 1 and out.loc["c", "station_within_500m"] == 1
    assert out.loc["a", "log_dist_station"] == pytest.approx(np.log(400.0))
    assert out.loc["b", ["dist_station_m", "log_dist_station", "station_within_500m", "nearest_station"]].isna().all()


# --- Output-level checks (skip until the scripts have been run) -----------------------------
F9_OUT, F11_OUT, F0_OUT, F7_OUT = (FEAT / n for n in
                                   ("f9_f10_census.csv", "f11_station.csv", "f0_openings.csv", "f7_region.csv"))


@pytest.mark.skipif(not F9_OUT.exists(), reason="run f9_f10_census.py first")
def test_f9_output_as_of_and_shape():
    out = pd.read_csv(F9_OUT, dtype={"licence_no": str})
    assert list(out.columns) == f9.OUT_COLS
    assert out["opening_date"].str.fullmatch(r"\d{4}-\d{2}-\d{2}").all()
    out["opening_date"] = pd.to_datetime(out["opening_date"])
    assert not out.duplicated(["licence_no", "opening_date"]).any()
    # leakage: the census used is dated before the opening
    assert (out["census_year"].map(f9.CENSUS_ASOF) < out["opening_date"]).all()
    assert out["income_rank"].dropna().between(1, 140).all()
    assert out["income_pctile"].dropna().between(1 / 140, 1).all()
    assert out["renter_share"].dropna().between(0, 1).all()
    if F0_OUT.exists() and F7_OUT.exists():
        f0 = pd.read_csv(F0_OUT, dtype={"licence_no": str}, usecols=["licence_no"])
        f7 = pd.read_csv(F7_OUT, dtype={"licence_no": str}, usecols=["licence_no", "nbhd140_id"])
        assert len(out) == len(f0)
        m = out.merge(f7, on="licence_no", validate="one_to_one")
        miss = m["nbhd140_id"].isna()
        assert m.loc[miss, ["pop_density", "income_rank", "renter_share"]].isna().all().all()
        assert m.loc[~miss, ["pop_density", "income_rank", "renter_share"]].notna().all().all()


@pytest.mark.skipif(not F11_OUT.exists(), reason="run f11_station.py first")
def test_f11_output_shape():
    out = pd.read_csv(F11_OUT, dtype={"licence_no": str})
    assert list(out.columns) == f11.OUT_COLS
    assert out["opening_date"].str.fullmatch(r"\d{4}-\d{2}-\d{2}").all()
    assert not out.duplicated(["licence_no", "opening_date"]).any()
    has = out["dist_station_m"].notna()
    assert (out.loc[has, "station_within_500m"] == (out.loc[has, "dist_station_m"] <= 500).astype(int)).all()
    assert out.loc[~has, ["station_within_500m", "nearest_station", "log_dist_station"]].isna().all().all()
    if F0_OUT.exists():
        f0 = pd.read_csv(F0_OUT, dtype={"licence_no": str}, usecols=["licence_no", "x_2952"])
        m = out.merge(f0, on="licence_no", validate="one_to_one")
        assert len(m) == len(f0)
        assert (m["dist_station_m"].notna() == m["x_2952"].notna()).all()


@pytest.mark.skipif(not (F11_OUT.exists() and f11.GTFS_2017.exists() and f11.GTFS_NOW.exists()),
                    reason="needs f11_station.csv and both GTFS zips")
def test_f11_output_nearest_station_open_on_opening_date():
    out = pd.read_csv(F11_OUT, dtype={"licence_no": str}, parse_dates=["opening_date"])
    stations = f11.build_stations(check_sha=False)
    st = out.dropna(subset=["nearest_station"]).merge(
        stations[["station", "open_from", "open_until"]], left_on="nearest_station", right_on="station")
    assert len(st) == out["nearest_station"].notna().sum()
    assert (st["open_from"] <= st["opening_date"]).all()
    assert (st["open_until"].isna() | (st["opening_date"] < st["open_until"])).all()
    # Spadina extension stations only after public service began
    tysse = stations.loc[stations["open_from"] > "2017-01-01", "station"]
    assert (out.loc[out["nearest_station"].isin(tysse), "opening_date"] >= "2017-12-17").all()
