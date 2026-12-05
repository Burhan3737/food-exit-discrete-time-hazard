import pandas as pd
import pytest

import f0_openings as f0
from conftest import FEAT

T = pd.Timestamp


def lic_frame(rows):
    df = pd.DataFrame(rows, columns=["licence_no", "building_key", "op_clean", "cl_clean", "issued", "cancel_date"])
    df["issued"] = pd.to_datetime(df["issued"])
    df["cancel_date"] = pd.to_datetime(df["cancel_date"])
    return df


def run(df, snap=T("2026-12-03")):
    anyp, same = f0.find_successors(df)
    df["business_id"], _ = f0.link_businesses(df, same)
    return df, f0.build_businesses(df, anyp, snap)


def test_cafe_roma_example():
    df = lic_frame([
        ("L1", "AP812", "CAFE ROMA", "M ROSSI", "2014-01-15", "2016-04-15"),
        ("L2", "AP812", "CAFE ROMA", "2468 ONTARIO", "2016-05-10", "2018-03-15"),
        ("L3", "AP812", "SUSHI GO", "K TANAKA", "2018-07-10", None),
    ])
    df, biz = run(df)
    bid = df.set_index("licence_no")["business_id"]
    assert bid["L1"] == bid["L2"] != bid["L3"]
    roma, sushi = biz.loc[bid["L1"]], biz.loc[bid["L3"]]
    assert roma["licence_no"] == "L1" and roma["opening_date"] == T("2014-01-15")
    assert roma["n_licences"] == 2 and roma["e2_exit"] == 1
    assert roma["exit_date"] == T("2018-03-15") and roma["exit_year"] == 4
    assert sushi["e2_exit"] == 0 and pd.isna(sushi["exit_date"]) and sushi["opening_date"] == T("2018-07-10")


def test_owner_match_and_window():
    df = lic_frame([
        ("A1", "B", "OLD NAME", "OWNER X", "2012-01-01", "2013-01-01"),
        ("A2", "B", "NEW NAME", "OWNER X", "2012-12-15", None),       # same owner, 17 days before cancel
        ("C1", "B", "PIZZA", "P", "2012-01-01", "2013-01-01"),
        ("C2", "B", "PIZZA", "Q", "2013-08-01", None),                # same name but 212 days later
    ])
    df, biz = run(df)
    bid = df.set_index("licence_no")["business_id"]
    assert bid["A1"] == bid["A2"]
    assert bid["C1"] != bid["C2"]


def test_still_open_rule():
    df = lic_frame([("X", "B", "N", "O", "2020-01-01", "2026-10-01")])  # cancelled < 180 days before snapshot
    _, biz = run(df)
    assert biz.iloc[0]["e2_exit"] == 0 and biz.iloc[0]["e1_exit_last"] == 1


def test_e3_flag():
    df = lic_frame([
        ("A", "B", "ONE", "O1", "2012-01-01", "2014-01-01"),
        ("Z", "B", "TWO", "O2", "2014-02-01", None),   # different business in window -> E2 exit, not E3
    ])
    df, biz = run(df)
    a = biz.loc[df.set_index("licence_no").loc["A", "business_id"]]
    assert a["e2_exit"] == 1 and a["e3_exit_last"] == 0


def test_exit_year_and_split():
    o = pd.Series(pd.to_datetime(["2014-01-01", "2014-01-01", "2014-01-01"]))
    e = pd.Series(pd.to_datetime(["2014-03-01", "2015-12-31", None]))
    y = f0.exit_year(o, e)
    assert y.iloc[0] == 1 and y.iloc[1] == 2 and pd.isna(y.iloc[2])
    s = f0.split_for(pd.Series(pd.to_datetime(["2010-01-01", "2014-12-31", "2015-06-01", "2017-12-31", "2019-12-31"])))
    assert s.tolist() == ["train", "train", "validate", "test", "unused"]


@pytest.mark.skipif(not (FEAT / "f0_openings.csv").exists(), reason="run f0_openings.py first")
def test_outputs():
    op = pd.read_csv(FEAT / "f0_openings.csv", parse_dates=["opening_date"])
    lic = pd.read_csv(FEAT / "f0_licences.csv", parse_dates=["issued"])
    assert list(op.columns) == f0.OPEN_COLS and list(lic.columns) == f0.LIC_COLS
    assert not op.duplicated(["licence_no", "opening_date"]).any()
    main = op["opening_date"].between("2010-01-01", "2019-12-31")
    prod = op["opening_date"].between("2022-01-01", "2023-12-31")
    assert (main | prod).all()                                  # 2020-21 (COVID) never built
    assert ((op["split"] == "production") == prod).all()        # production = 2022-23 exactly (A11)
    assert lic["licence_no"].is_unique and lic["business_id"].notna().all()
    # as-of / opening rule: no opening's business contains a licence issued before 2010
    pre = set(lic.loc[lic["issued"] < "2010-01-01", "business_id"])
    assert not op["business_id"].isin(pre).any()
    # no licence in an opening's business is issued before its opening date
    m = lic.merge(op[["business_id", "opening_date"]], on="business_id")
    assert (m["issued"] >= m["opening_date"]).all()
    assert "Client Name" not in op.columns and "cl_clean" not in op.columns
