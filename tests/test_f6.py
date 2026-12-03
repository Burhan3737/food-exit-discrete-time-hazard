import pandas as pd
import pytest

import f6_same_address as f6
from conftest import FEAT

E = "EATING OR DRINKING ESTABLISHMENT"
R = "TAKE-OUT OR RETAIL FOOD ESTABLISHMENT"


def frames():
    op = pd.DataFrame({"licence_no": ["S1"], "opening_date": pd.to_datetime(["2014-03-01"]),
                       "building_key": ["APPLAZA"], "business_id": ["S1"], "category": [E]})
    lic = pd.DataFrame([
        ("S1", "APPLAZA", "S1", E, "2014-03-01", None),          # Sushi Go itself
        ("P1", "APPLAZA", "P1", E, "2010-05-01", None),          # Pizza Hub: counts
        ("T1", "APPLAZA", "T1", R, "2012-02-01", "2015-06-01"),  # Thai Box: counts
        ("B1", "APPLAZA", "B1", E, "2011-01-01", "2013-12-15"),  # Burger Bay: closed before
        ("C1", "APPLAZA", "C1", E, "2014-05-01", None),          # Taco Stop: opens after
        ("D1", "APPLAZA", "D1", E, "2012-01-01", "2014-03-01"),  # cancelled ON d: not open
        ("E1", "APPLAZA", "E1", E, "2014-03-01", None),          # issued ON d: not before
        ("P2", "APPLAZA", "P1", E, "2013-01-01", None),          # 2nd licence of Pizza Hub
        ("X1", "APOTHER", "X1", E, "2010-01-01", None),          # other building
    ], columns=["licence_no", "building_key", "business_id", "category", "issued", "cancel_date"])
    lic["issued"] = pd.to_datetime(lic["issued"])
    lic["cancel_date"] = pd.to_datetime(lic["cancel_date"])
    return op, lic


def test_sushi_go_example():
    op, lic = frames()
    out, _ = f6.compute(op, lic)
    r = out.iloc[0]
    assert r["n_food_same_addr"] == 2           # Pizza Hub (2 licences, 1 business) + Thai Box
    assert r["n_same_type_same_addr"] == 1      # only Pizza Hub is eating/drinking
    assert r["shared_addr"] == 1


def test_as_of_rule():
    op, lic = frames()
    _, p = f6.compute(op, lic)
    assert (p["issued"] < p["opening_date"]).all()
    assert (p["cancel_date"].isna() | (p["cancel_date"] > p["opening_date"])).all()
    assert (p["business_id_n"] != p["business_id"]).all()


def test_zero_when_alone():
    op, lic = frames()
    out, _ = f6.compute(op.assign(building_key="APNONE"), lic)
    assert out.iloc[0][["n_food_same_addr", "n_same_type_same_addr", "shared_addr"]].tolist() == [0, 0, 0]


@pytest.mark.skipif(not (FEAT / "f6_same_address.csv").exists(), reason="run f6 first")
def test_output_and_as_of_on_real_data():
    op = pd.read_csv(FEAT / "f0_openings.csv", parse_dates=["opening_date"])
    lic = pd.read_csv(FEAT / "f0_licences.csv", parse_dates=["issued", "cancel_date"])
    out = pd.read_csv(FEAT / "f6_same_address.csv")
    assert list(out.columns) == f6.OUT_COLS and len(out) == len(op)
    _, p = f6.compute(op, lic)
    assert (p["issued"] < p["opening_date"]).all()
    assert (p["cancel_date"].isna() | (p["cancel_date"] > p["opening_date"])).all()
