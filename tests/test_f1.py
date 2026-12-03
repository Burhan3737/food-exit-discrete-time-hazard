import pandas as pd
import pytest

import f1_category as f1
from common import FOOD_CATEGORIES, MOBILE_CATEGORIES
from conftest import FEAT


def frame(cats):
    return pd.DataFrame({"licence_no": [f"L{i}" for i in range(len(cats))],
                         "opening_date": pd.to_datetime(["2014-03-01"] * len(cats)),
                         "category": cats})


def test_mapping():
    op = frame(["EATING OR DRINKING ESTABLISHMENT", "TAKE-OUT OR RETAIL FOOD ESTABLISHMENT",
                "EXPANDED EATING/DRINKING ESTABLISHMENT"])
    out = f1.compute(op)
    assert list(out.columns) == f1.OUT_COLS
    assert out["food_type"].tolist() == ["EATING_DRINKING", "TAKEOUT_RETAIL", "EATING_DRINKING"]
    assert out["is_eating"].tolist() == [1, 0, 1]


def test_unknown_or_mobile_category_fails():
    with pytest.raises(ValueError):
        f1.compute(frame(["MOBILE VENDING (FOOD TRUCK)"]))
    assert not set(MOBILE_CATEGORIES) & set(FOOD_CATEGORIES)


def test_as_of_uses_only_the_opening_licence():
    # the opening's own category decides; nothing dated after d is read
    op = frame(["TAKE-OUT OR RETAIL FOOD ESTABLISHMENT"])
    out = f1.compute(op)
    assert out.iloc[0]["food_type"] == "TAKEOUT_RETAIL"
    assert out[["licence_no", "opening_date"]].equals(op[["licence_no", "opening_date"]])


@pytest.mark.skipif(not (FEAT / "f1_category.csv").exists(), reason="run f1 first")
def test_output_on_real_data():
    op = pd.read_csv(FEAT / "f0_openings.csv", dtype={"licence_no": str})
    out = pd.read_csv(FEAT / "f1_category.csv", dtype={"licence_no": str})
    assert list(out.columns) == f1.OUT_COLS and len(out) == len(op)
    assert not out.duplicated(["licence_no", "opening_date"]).any()
    assert (out[["licence_no", "opening_date"]].values == op[["licence_no", "opening_date"]].values).all()
    assert out["food_type"].isin({"EATING_DRINKING", "TAKEOUT_RETAIL"}).all()
    assert not op["category"].isin(MOBILE_CATEGORIES).any()
