import numpy as np
import pandas as pd
import pytest

import f4_f5_neighbours as f45
from conftest import FEAT

E = "EATING OR DRINKING ESTABLISHMENT"
R = "TAKE-OUT OR RETAIL FOOD ESTABLISHMENT"
X0, Y0 = 315000.0, 4835000.0
D = "2014-03-01"


def opening(category=E, x=X0, y=Y0, bkey="APFOCAL"):
    return pd.DataFrame({"licence_no": ["F1"], "opening_date": pd.to_datetime([D]),
                         "business_id": ["F1"], "category": [category], "building_key": [bkey],
                         "x_2952": [x], "y_2952": [y]})


def licences(rows):
    """rows: (licence_no, business_id, category, building_key, dx, issued, cancel_date)."""
    lic = pd.DataFrame(rows, columns=["licence_no", "business_id", "category", "building_key", "dx",
                                      "issued", "cancel_date"])
    lic["x_2952"] = X0 + lic.pop("dx").astype(float)
    lic["y_2952"] = Y0
    lic["issued"] = pd.to_datetime(lic["issued"])
    lic["cancel_date"] = pd.to_datetime(lic["cancel_date"])
    return lic


def counts(op, lic):
    f4, f5, p = f45.compute(op, lic)
    return f4.iloc[0], f5.iloc[0], p


def test_ring_boundaries():
    lic = licences([
        ("A", "A", E, "B_A", 100.0, "2010-01-01", None),    # exactly 100 m -> ring 1
        ("B", "B", E, "B_B", 100.01, "2010-01-01", None),   # ring 2
        ("C", "C", E, "B_C", 250.0, "2010-01-01", None),    # ring 2
        ("D", "D", E, "B_D", 250.01, "2010-01-01", None),   # ring 3
        ("G", "G", E, "B_G", 500.0, "2010-01-01", None),    # ring 3
        ("H", "H", E, "B_H", 500.01, "2010-01-01", None),   # excluded
        ("Z", "Z", E, "B_Z", 0.0, "2010-01-01", None),      # 0 m, other building -> ring 1
    ])
    f4, _, _ = counts(opening(), lic)
    assert [f4["n_same_cat_0_100m"], f4["n_same_cat_100_250m"], f4["n_same_cat_250_500m"]] == [2, 2, 2]
    assert f4["dens_same_cat_0_100m"] == pytest.approx(2 / (np.pi * 0.1 ** 2), abs=1e-3)
    assert f4["dens_same_cat_250_500m"] == pytest.approx(2 / (np.pi * (0.5 ** 2 - 0.25 ** 2)), abs=1e-3)


def test_as_of_rule():
    lic = licences([
        ("I", "I", E, "B_I", 50, D, None),                  # issued on d: not counted
        ("C", "C", E, "B_C", 50, "2010-01-01", D),          # cancelled on d: not counted
        ("K", "K", E, "B_K", 50, "2010-01-01", "2014-03-02"),  # cancelled after d: counted
        ("L", "L", E, "B_L", 50, "2010-01-01", "2013-01-01"),  # cancelled before d
        ("M", "M", E, "B_M", 50, "2015-01-01", None),       # issued after d
        ("N", "N", E, "B_N", 50, "2014-02-28", None),       # issued the day before: counted
    ])
    f4, _, p = counts(opening(), lic)
    assert f4["n_same_cat_0_100m"] == 2
    assert sorted(p["licence_no_n"]) == ["K", "N"]
    assert (p["issued"] < p["opening_date"]).all()
    assert (p["cancel_date"].isna() | (p["cancel_date"] > p["opening_date"])).all()


def test_focal_business_and_same_building_excluded():
    lic = licences([
        ("F1", "F1", E, "APFOCAL", 0, "2010-01-01", None),  # the opening itself
        ("F0", "F1", E, "B_OLD", 80, "2010-01-01", None),   # focal business elsewhere
        ("S", "S", E, "APFOCAL", 0, "2010-01-01", None),    # same building: F6's job
        ("S2", "S2", E, "APFOCAL", 150, "2010-01-01", None),  # same building key, far point
        ("O", "O", E, "B_O", 30, "2010-01-01", None),       # counts
    ])
    f4, _, p = counts(opening(), lic)
    assert f4["n_same_cat_0_100m"] == 1 and f4["n_same_cat_100_250m"] == 0
    assert set(p["business_id_n"]) == {"O"}


def test_business_open_in_focal_building_not_counted_elsewhere():
    # business W has a licence in the focal building (counted by F6) and one 200 m away
    lic = licences([
        ("W1", "W", E, "APFOCAL", 0, "2010-01-01", None),
        ("W2", "W", E, "B_W", 200, "2010-01-01", None),
    ])
    f4, _, _ = counts(opening(), lic)
    assert f4["n_same_cat_100_250m"] == 0


def test_one_business_with_several_licences_counted_once():
    lic = licences([
        ("P1", "P", E, "B_P1", 40, "2010-01-01", None),
        ("P2", "P", E, "B_P2", 60, "2012-01-01", None),
        ("P3", "P", E, "B_P3", 300, "2012-01-01", None),    # same business further away
        ("Q1", "Q", R, "B_Q1", 120, "2010-01-01", None),
        ("Q2", "Q", R, "B_Q2", 130, "2011-01-01", None),
    ])
    f4, f5, _ = counts(opening(), lic)
    assert [f4["n_same_cat_0_100m"], f4["n_same_cat_100_250m"], f4["n_same_cat_250_500m"]] == [1, 0, 0]
    assert f5["n_other_cat_0_250m"] == 1 and f5["n_retail_food_0_250m"] == 1


def test_f5_other_and_retail_by_opening_type():
    lic = licences([
        ("E1", "E1", E, "B1", 100, "2010-01-01", None),
        ("R1", "R1", R, "B2", 200, "2010-01-01", None),
        ("R2", "R2", R, "B3", 260, "2010-01-01", None),     # beyond 250 m
    ])
    _, f5e, _ = counts(opening(E), lic)
    assert [f5e["n_other_cat_0_250m"], f5e["n_retail_food_0_250m"]] == [1, 1]
    f4r, f5r, _ = counts(opening(R), lic)
    assert [f5r["n_other_cat_0_250m"], f5r["n_retail_food_0_250m"]] == [1, 1]
    assert [f4r["n_same_cat_100_250m"], f4r["n_same_cat_250_500m"]] == [1, 1]


def test_no_coordinates_gives_nan_and_neighbour_without_xy_skipped():
    lic = licences([("A", "A", E, "B_A", 10, "2010-01-01", None),
                    ("B", "B", E, "B_B", 20, "2010-01-01", None)])
    lic.loc[1, ["x_2952", "y_2952"]] = np.nan
    f4, f5, _ = counts(opening(x=np.nan, y=np.nan), lic)
    assert f4[f45.N_COLS + f45.DENS_COLS].isna().all() and f5[f45.F5_COLS[2:]].isna().all()
    f4, _, _ = counts(opening(), lic)
    assert f4["n_same_cat_0_100m"] == 1


def test_zero_when_alone():
    f4, f5, _ = counts(opening(), licences([("A", "A", E, "B_A", 900, "2010-01-01", None)]))
    assert f4[f45.N_COLS].tolist() == [0, 0, 0] and f5[f45.F5_COLS[2:]].tolist() == [0, 0]


@pytest.mark.skipif(not (FEAT / "f4_same_category.csv").exists()
                    or not (FEAT / "f5_other_category.csv").exists(), reason="run f4_f5 first")
def test_outputs_on_real_data():
    op = pd.read_csv(FEAT / "f0_openings.csv", dtype={"licence_no": str})
    f4 = pd.read_csv(FEAT / "f4_same_category.csv", dtype={"licence_no": str})
    f5 = pd.read_csv(FEAT / "f5_other_category.csv", dtype={"licence_no": str})
    assert list(f4.columns) == f45.F4_COLS and list(f5.columns) == f45.F5_COLS
    for out in (f4, f5):
        assert len(out) == len(op) and not out.duplicated(f45.KEY).any()
        assert out[f45.KEY].equals(op[f45.KEY])
    no_xy = op["x_2952"].isna()
    assert f4.loc[no_xy, f45.N_COLS].isna().all().all()
    assert f4.loc[~no_xy, f45.N_COLS].notna().all().all()


@pytest.mark.skipif(not (FEAT / "f0_licences.csv").exists(), reason="run f0 first")
def test_as_of_on_real_data():
    op = pd.read_csv(FEAT / "f0_openings.csv", parse_dates=["opening_date"], dtype={"licence_no": str})
    lic = pd.read_csv(FEAT / "f0_licences.csv", parse_dates=["issued", "cancel_date"],
                      dtype={"licence_no": str})
    _, _, p = f45.compute(op, lic)
    assert (p["issued"] < p["opening_date"]).all()
    assert (p["cancel_date"].isna() | (p["cancel_date"] > p["opening_date"])).all()
    assert (p["business_id_n"] != p["business_id"]).all()
    assert (p["building_key_n"] != p["building_key"]).all()
    assert (p["dist"] <= 500).all()
