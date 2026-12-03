"""F6: other food businesses already open in the same building on the opening day.

Building = building_key from F0 (D5: Address Point root, so one mall with several
street numbers is one building). Count is kept raw (D6).
Output: data/features/f6_same_address.csv (+ f6_report.txt)
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FEAT, FOOD_CATEGORIES, write_report  # noqa: E402

OUT_COLS = ["licence_no", "opening_date", "n_food_same_addr", "n_same_type_same_addr", "shared_addr"]


def counted_pairs(op: pd.DataFrame, lic: pd.DataFrame) -> pd.DataFrame:
    """All (opening, other licence) pairs that count: same building_key, open on d (AS-OF RULE:
    issued < d and (cancel blank or cancel > d)), other business."""
    p = op[["licence_no", "opening_date", "building_key", "business_id", "type"]].merge(
        lic[["licence_no", "building_key", "business_id", "type", "issued", "cancel_date"]],
        on="building_key", suffixes=("", "_n"))
    d = p["opening_date"]
    keep = ((p["issued"] < d) & (p["cancel_date"].isna() | (p["cancel_date"] > d))
            & (p["business_id_n"] != p["business_id"]))
    return p[keep]


def compute(op: pd.DataFrame, lic: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    op = op.assign(type=op["category"].map(FOOD_CATEGORIES))
    lic = lic.assign(type=lic["category"].map(FOOD_CATEGORIES))
    p = counted_pairs(op, lic)
    key = ["licence_no", "opening_date"]
    n_all = p.groupby(key)["business_id_n"].nunique().rename("n_food_same_addr")
    n_same = (p[p["type_n"] == p["type"]].groupby(key)["business_id_n"].nunique()
              .rename("n_same_type_same_addr"))
    out = op[key].merge(n_all, on=key, how="left").merge(n_same, on=key, how="left")
    out[["n_food_same_addr", "n_same_type_same_addr"]] = (
        out[["n_food_same_addr", "n_same_type_same_addr"]].fillna(0).astype(int))
    out["shared_addr"] = (out["n_food_same_addr"] >= 1).astype(int)
    return out[OUT_COLS], p


def main() -> None:
    op = pd.read_csv(FEAT / "f0_openings.csv", parse_dates=["opening_date"], dtype={"licence_no": str})
    lic = pd.read_csv(FEAT / "f0_licences.csv", parse_dates=["issued", "cancel_date"],
                      dtype={"licence_no": str})
    out, pairs = compute(op, lic)

    # checks
    assert len(out) == len(op) and not out.duplicated(["licence_no", "opening_date"]).any()
    assert (pairs["issued"] < pairs["opening_date"]).all()
    assert (pairs["cancel_date"].isna() | (pairs["cancel_date"] > pairs["opening_date"])).all()
    assert (pairs["business_id_n"] != pairs["business_id"]).all()

    n = out["n_food_same_addr"]
    rep = ["F6 report", f"rows: {len(out)} (F0 openings: {len(op)})",
           f"shared_addr = 1: {out['shared_addr'].mean():.1%}",
           f"n_food_same_addr: mean {n.mean():.2f}, median {n.median():.0f}, p90 {n.quantile(.9):.0f}, "
           f"p99 {n.quantile(.99):.0f}, max {n.max()}",
           "distribution (capped display at 10+):",
           n.clip(upper=10).value_counts().sort_index().rename(index={10: "10+"}).to_string(),
           f"n_same_type_same_addr: mean {out['n_same_type_same_addr'].mean():.2f}, max {out['n_same_type_same_addr'].max()}",
           f"openings with a text (unmatched) building key: {op['building_key'].str.startswith('TXT').sum()}",
           "", "Top 10 building keys by food licences over all time (for a manual look):"]
    top = lic.groupby("building_key").agg(n_licences=("licence_no", "size"),
                                          n_businesses=("business_id", "nunique"),
                                          example_address=("address_clean", lambda s: s.mode().iat[0]))
    rep.append(top.sort_values("n_licences", ascending=False).head(10).to_string())
    rep += ["", "Top 10 openings by n_food_same_addr:",
            out.merge(op[["licence_no", "opening_date", "address_clean"]])
            .sort_values("n_food_same_addr", ascending=False).head(10).to_string(index=False)]
    out.to_csv(FEAT / "f6_same_address.csv", index=False, date_format="%Y-%m-%d")
    write_report("f6_report.txt", rep)
    print("\n".join(rep))


if __name__ == "__main__":
    main()
