import pandas as pd
import pytest

import f2_operator_history as f2
from conftest import FEAT

D = pd.Timestamp("2014-03-01")
COLS = ["licence_no", "business_id", "building_key", "op_clean", "cl_clean", "issued", "cancel_date"]


def lic_frame(rows):
    df = pd.DataFrame(rows, columns=COLS)
    df["issued"] = pd.to_datetime(df["issued"])
    df["cancel_date"] = pd.to_datetime(df["cancel_date"])
    return df


def opening(licence_no="S1", business_id="S1", building_key="APHOME", d=D):
    return pd.DataFrame({"licence_no": [licence_no], "opening_date": [d],
                         "business_id": [business_id], "building_key": [building_key]})


def run(rows, **kw):
    out, cp, pp = f2.compute(opening(**kw), lic_frame(rows))
    return out.iloc[0], cp, pp


def own():
    return ("S1", "S1", "APHOME", "SUSHI GO", "K TANAKA", "2014-03-01", None)


def test_operator_as_of_rule():
    r, _, pp = run([
        own(),
        ("A1", "A1", "APA", "NOODLE BAR", "K TANAKA", "2011-01-01", "2013-05-01"),  # counts, cancel before d
        ("A2", "A2", "APB", "RAMEN HUT", "K TANAKA", "2012-01-01", "2014-03-01"),   # counts, cancel ON d: not a cancel
        ("A3", "A3", "APC", "UDON CO", "K TANAKA", "2012-06-01", "2015-01-01"),     # counts, cancel after d
        ("A4", "A4", "APD", "TEMPURA", "K TANAKA", "2014-03-01", None),             # issued ON d: not counted
        ("A5", "A5", "APE", "BENTO", "K TANAKA", "2016-01-01", "2016-06-01"),       # issued after d
    ])
    assert r["n_operator_prior_licences"] == 3
    assert r["n_operator_prior_cancels"] == 1
    assert r["operator_has_prior_licence"] == 1 and r["operator_has_prior_cancel"] == 1
    assert (pp["issued"] < pp["opening_date"]).all()
    f2.check_as_of(*run([own()])[1:])


def test_own_business_licences_excluded():
    r, _, _ = run([
        own(),
        ("S0", "S1", "APHOME", "SUSHI GO", "K TANAKA", "2010-01-01", "2013-12-01"),  # same business, earlier
        ("B1", "B1", "APHOME", "OLD DINER", "K TANAKA", "2009-01-01", "2012-01-01"),  # other business, same bldg
    ])
    assert r["n_operator_prior_licences"] == 1 and r["n_operator_prior_cancels"] == 1


def test_empty_names_never_match():
    rows = [("S1", "S1", "APHOME", "", "", "2014-03-01", None)]
    rows += [(f"E{i}", f"E{i}", f"AP{i}", "", "", "2011-01-01", "2012-01-01") for i in range(8)]
    r, cp, pp = run(rows)
    assert r["n_chain_other_addr"] == 0 and r["is_chain"] == 0
    assert r["n_operator_prior_licences"] == 0 and r["n_operator_prior_cancels"] == 0
    assert r["operator_name_missing"] == 1
    assert cp.empty and pp.empty


def test_chain_threshold_distinct_other_buildings():
    def rows(n_other):
        r = [own(), ("H2", "H2", "APHOME", "SUSHI GO", "X", "2012-01-01", None)]       # own building: excluded
        r += [(f"C{i}", f"C{i}", f"AP{i}", "SUSHI GO", f"F{i}", "2012-01-01", None) for i in range(n_other)]
        r += [("C0B", "C0B", "AP0", "SUSHI GO", "F0", "2013-01-01", None)]               # same building twice
        r += [("LATE", "LATE", "APLATE", "SUSHI GO", "Z", "2014-03-01", None)]           # issued on d
        return r
    r4, cp, _ = run(rows(4))
    assert r4["n_chain_other_addr"] == 4 and r4["is_chain"] == 0
    assert (cp["building_key_n"] != cp["building_key"]).all() and (cp["issued"] < cp["opening_date"]).all()
    r5, _, _ = run(rows(5))
    assert r5["n_chain_other_addr"] == 5 and r5["is_chain"] == 1
    assert r5["operator_name_missing"] == 0


def test_chain_counts_cancelled_licences_issued_before_d():
    # "licensed at an address before d": a licence issued before d counts even if it has since closed
    rows = [own()] + [(f"C{i}", f"C{i}", f"AP{i}", "SUSHI GO", "F", "2010-01-01", "2011-01-01")
                      for i in range(5)]
    r, _, _ = run(rows)
    assert r["is_chain"] == 1


@pytest.mark.skipif(not (FEAT / "f2_operator_history.csv").exists(), reason="run f2 first")
def test_output_on_real_data():
    op = pd.read_csv(FEAT / "f0_openings.csv", dtype={"licence_no": str})
    out = pd.read_csv(FEAT / "f2_operator_history.csv", dtype={"licence_no": str})
    assert list(out.columns) == f2.OUT_COLS and len(out) == len(op)
    assert not out.duplicated(["licence_no", "opening_date"]).any()
    assert (out[["licence_no", "opening_date"]].values == op[["licence_no", "opening_date"]].values).all()
    assert out.notna().all().all()
    assert (out["n_operator_prior_cancels"] <= out["n_operator_prior_licences"]).all()
    assert (out["is_chain"] == (out["n_chain_other_addr"] >= f2.CHAIN_MIN)).all()


@pytest.mark.skipif(not (FEAT / "f2_operator_history.csv").exists(), reason="run f2 first")
def test_as_of_on_real_data():
    op = pd.read_csv(FEAT / "f0_openings.csv", parse_dates=["opening_date"], dtype={"licence_no": str})
    lic = pd.read_csv(FEAT / "f0_licences.csv", parse_dates=["issued", "cancel_date"], dtype={"licence_no": str})
    _, cp, pp = f2.compute(op, f2.load_names(lic))
    f2.check_as_of(cp, pp)
