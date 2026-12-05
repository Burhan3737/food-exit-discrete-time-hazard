import pandas as pd
import pytest

import f3_opening_time as f3
from conftest import FEAT

EXPECTED = {1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring", 6: "Summer",
            7: "Summer", 8: "Summer", 9: "Fall", 10: "Fall", 11: "Fall", 12: "Winter"}


def test_all_twelve_months():
    op = pd.DataFrame({"licence_no": [f"L{m}" for m in range(1, 13)],
                       "opening_date": pd.to_datetime([f"2013-{m:02d}-15" for m in range(1, 13)])})
    out = f3.compute(op)
    assert list(out.columns) == f3.OUT_COLS
    assert dict(zip(out["opening_month"], out["opening_season"])) == EXPECTED
    assert (out["opening_year"] == 2013).all() and (out["opening_year_c"] == 3).all()


def test_boundaries_and_trend():
    op = pd.DataFrame({"licence_no": ["A", "B", "C", "D"],
                       "opening_date": pd.to_datetime(["2010-01-01", "2010-02-28", "2019-12-31",
                                                       "2016-02-29"])})
    out = f3.compute(op)
    assert out["opening_season"].tolist() == ["Winter", "Winter", "Winter", "Winter"]
    assert out["opening_year_c"].tolist() == [0, 0, 9, 6]


def test_one_row_per_opening_as_of():
    # only the opening date itself is used: output keys equal input keys, one row each
    op = pd.DataFrame({"licence_no": ["A", "B"], "opening_date": pd.to_datetime(["2012-06-01", "2012-06-01"])})
    out = f3.compute(op)
    assert len(out) == 2 and out[["licence_no", "opening_date"]].equals(op)


@pytest.mark.skipif(not (FEAT / "f3_opening_time.csv").exists(), reason="run f3 first")
def test_output_on_real_data():
    op = pd.read_csv(FEAT / "f0_openings.csv", dtype={"licence_no": str})
    out = pd.read_csv(FEAT / "f3_opening_time.csv", dtype={"licence_no": str})
    assert list(out.columns) == f3.OUT_COLS and len(out) == len(op)
    assert not out.duplicated(["licence_no", "opening_date"]).any()
    assert (out[["licence_no", "opening_date"]].values == op[["licence_no", "opening_date"]].values).all()
    m = pd.to_datetime(out["opening_date"]).dt.month
    assert (out["opening_month"] == m).all()
    assert (out["opening_season"] == m.map(EXPECTED)).all()
    assert (out["opening_year_c"].between(0, 9) | out["opening_year_c"].between(12, 13)).all()   # 2010-19, 2022-23
