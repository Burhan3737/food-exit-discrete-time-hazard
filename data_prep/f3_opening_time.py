"""F3: opening month, season and year (calendar controls and linear trend).

Season: Dec-Feb Winter, Mar-May Spring, Jun-Aug Summer, Sep-Nov Fall.
opening_year_c = opening_year - 2010 (trend term centred on the first opening year).
Output: data/features/f3_opening_time.csv (+ f3_report.txt)
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FEAT, write_report  # noqa: E402

BASE_YEAR = 2010
SEASONS = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
           6: "Summer", 7: "Summer", 8: "Summer", 9: "Fall", 10: "Fall", 11: "Fall"}
OUT_COLS = ["licence_no", "opening_date", "opening_month", "opening_season", "opening_year", "opening_year_c"]


def compute(op: pd.DataFrame) -> pd.DataFrame:
    out = op[["licence_no", "opening_date"]].copy()
    d = pd.to_datetime(out["opening_date"])
    out["opening_month"] = d.dt.month.astype(int)
    out["opening_season"] = out["opening_month"].map(SEASONS)
    out["opening_year"] = d.dt.year.astype(int)
    out["opening_year_c"] = out["opening_year"] - BASE_YEAR
    return out[OUT_COLS]


def main() -> None:
    op = pd.read_csv(FEAT / "f0_openings.csv", parse_dates=["opening_date"], dtype={"licence_no": str})
    out = compute(op)
    assert len(out) == len(op) and not out.duplicated(["licence_no", "opening_date"]).any()
    assert out["opening_season"].notna().all()

    jan1 = (out["opening_month"] == 1) & (op["opening_date"].dt.day == 1)
    rep = ["F3 report (opening time)", f"rows: {len(out)} (F0 openings: {len(op)})",
           f"missing values: {int(out.isna().sum().sum())}", "",
           "opening_season:", out["opening_season"].value_counts()
           .reindex(["Winter", "Spring", "Summer", "Fall"]).to_string(), "",
           "opening_month:", out["opening_month"].value_counts().sort_index().to_string(), "",
           "opening_year (opening_year_c = year - 2010):",
           out.groupby(["opening_year", "opening_year_c"]).size().to_string(), "",
           f"openings issued on 1 January: {int(jan1.sum())} ({jan1.mean():.2%})",
           "season share by split:",
           pd.crosstab(op["split"], out["opening_season"], normalize="index")
           [["Winter", "Spring", "Summer", "Fall"]].round(3).to_string()]
    out.to_csv(FEAT / "f3_opening_time.csv", index=False, date_format="%Y-%m-%d")
    write_report("f3_report.txt", rep)
    print("\n".join(rep))


if __name__ == "__main__":
    main()
