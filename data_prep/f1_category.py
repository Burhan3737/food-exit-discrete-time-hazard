"""F1: food type of each opening (mobile vending already removed by F0).

food_type = FOOD_CATEGORIES[category] of the business's first licence (EATING_DRINKING or
TAKEOUT_RETAIL); is_eating = 1 for EATING_DRINKING.
Output: data/features/f1_category.csv (+ f1_report.txt)
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FEAT, FOOD_CATEGORIES, MOBILE_CATEGORIES, write_report  # noqa: E402

OUT_COLS = ["licence_no", "opening_date", "food_type", "is_eating"]


def compute(op: pd.DataFrame) -> pd.DataFrame:
    out = op[["licence_no", "opening_date"]].copy()
    out["food_type"] = op["category"].map(FOOD_CATEGORIES)
    if out["food_type"].isna().any():
        bad = sorted(op.loc[out["food_type"].isna(), "category"].astype(str).unique())
        raise ValueError(f"categories without a food type: {bad}")
    out["is_eating"] = (out["food_type"] == "EATING_DRINKING").astype(int)
    return out[OUT_COLS]


def main() -> None:
    op = pd.read_csv(FEAT / "f0_openings.csv", parse_dates=["opening_date"], dtype={"licence_no": str})
    lic = pd.read_csv(FEAT / "f0_licences.csv", dtype={"licence_no": str})

    mob_op = int(op["category"].isin(MOBILE_CATEGORIES).sum())
    mob_lic = int(lic["category"].isin(MOBILE_CATEGORIES).sum())
    assert mob_op == 0, "mobile category among openings"
    assert mob_lic == 0, "mobile category among f0_licences"
    assert lic["category"].isin(FOOD_CATEGORIES).all(), "non-food category in f0_licences"

    out = compute(op)
    assert len(out) == len(op) and not out.duplicated(["licence_no", "opening_date"]).any()

    rep = ["F1 report (food category)", f"rows: {len(out)} (F0 openings: {len(op)})",
           f"missing values: {int(out.isna().sum().sum())}", "",
           "raw category, openings:", op["category"].value_counts().to_string(), "",
           "raw category, all food licences (f0_licences):", lic["category"].value_counts().to_string(), "",
           "food_type, openings:", out["food_type"].value_counts().to_string(),
           f"is_eating = 1: {out['is_eating'].mean():.1%}", "",
           "food_type share by split:",
           pd.crosstab(op["split"], out["food_type"], normalize="index").round(3).to_string(), "",
           f"mobile categories among openings: {mob_op}; among f0_licences: {mob_lic} (asserted 0)",
           f"food_type by opening year (share EATING_DRINKING): "
           + out.groupby(out["opening_date"].dt.year)["is_eating"].mean().round(3)
           .to_string().replace("\n", "; ")]
    out.to_csv(FEAT / "f1_category.csv", index=False, date_format="%Y-%m-%d")
    write_report("f1_report.txt", rep)
    print("\n".join(rep))


if __name__ == "__main__":
    main()
