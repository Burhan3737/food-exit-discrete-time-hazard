"""F0: geocoded openings table (shared base for every other feature).

Outputs
  data/features/f0_openings.csv   one row per food business opened 2010-01-01..2019-12-31, plus the
                                  evaluation-only production cohort opened 2022-01-01..2023-12-31
  data/features/f0_licences.csv   one row per food licence (all years) with business_id, building_key
  data/features/f0_report.txt

Owner names are used only for E2 matching: never written or printed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (FEAT, FOOD_CATEGORIES, MOBILE_CATEGORIES, RAW, Geocoder, building_key,  # noqa: E402
                    clean_address, clean_name, dinesafe_address_xy, load_address_points,
                    load_dinesafe, snapshot_date, write_report)

# ---- Frozen E2 settings (D1, confirmed 2026-12-03). Never tune for model results. ----
WINDOW_BEFORE_DAYS = 30
WINDOW_AFTER_DAYS = 180
NAME_MATCH = "exact"          # "exact" on cleaned names, or "fuzzy"
FUZZY_THRESHOLD = 90          # used only if NAME_MATCH == "fuzzy" (rapidfuzz ratio)
STILL_OPEN_DAYS = 180         # last cancel this close to the snapshot -> still open

OPEN_FROM, OPEN_TO = pd.Timestamp("2010-01-01"), pd.Timestamp("2019-12-31")
# Production cohort (decision A11): businesses opened after COVID, used ONLY to test the frozen model on
# current data. Never trained on, never used for a modelling choice. 2020-21 (COVID) are not built.
PROD_FROM, PROD_TO = pd.Timestamp("2022-01-01"), pd.Timestamp("2023-12-31")

OPEN_COLS = ["licence_no", "opening_date", "business_id", "split", "category", "address_clean",
             "address_point_id", "building_key", "x_2952", "y_2952", "lat", "lon", "ward",
             "geocode_method", "matched_exact", "n_licences", "last_cancel_date", "e2_exit",
             "exit_date", "exit_year", "e1_exit_last", "e3_exit_last"]
LIC_COLS = ["licence_no", "business_id", "category", "issued", "cancel_date", "address_clean",
            "address_point_id", "building_key", "x_2952", "y_2952", "geocode_method"]


def split_for(d: pd.Series) -> pd.Series:
    y = d.dt.year
    return pd.Series(np.select([y <= 2014, y == 2015, y <= 2017, y <= 2019, (y >= 2022) & (y <= 2023)],
                               ["train", "validate", "test", "unused", "production"], default=""), index=d.index)


def exit_year(opening: pd.Series, exit_: pd.Series) -> pd.Series:
    """ceil((exit - opening - 6 months) / 1 year), minimum 1; blank if no exit."""
    yrs = ((exit_ - opening).dt.days - 365.25 / 2) / 365.25
    out = np.ceil(yrs).clip(lower=1)
    return out.where(exit_.notna()).astype("Int64")


def names_match(a: pd.Series, b: pd.Series) -> pd.Series:
    if NAME_MATCH == "exact":
        return (a == b) & (a != "")
    from rapidfuzz import fuzz
    return pd.Series([bool(x) and bool(y) and fuzz.ratio(x, y) >= FUZZY_THRESHOLD
                      for x, y in zip(a, b)], index=a.index)


def find_successors(lic: pd.DataFrame, before: int = WINDOW_BEFORE_DAYS, after: int = WINDOW_AFTER_DAYS):
    """For each cancelled licence, candidate food licences at the same building_key issued in
    [cancel - before, cancel + after] (and after L itself was issued).
    Returns (pairs with any food licence, pairs with same operating or client name)."""
    L = lic.loc[lic["cancel_date"].notna(), ["licence_no", "building_key", "issued", "cancel_date",
                                            "op_clean", "cl_clean"]]
    C = lic[["licence_no", "building_key", "issued", "op_clean", "cl_clean"]]
    p = L.merge(C, on="building_key", suffixes=("", "_c"))
    p = p[(p["licence_no_c"] != p["licence_no"])
          & (p["issued_c"] > p["issued"])
          & (p["issued_c"] >= p["cancel_date"] - pd.Timedelta(days=before))
          & (p["issued_c"] <= p["cancel_date"] + pd.Timedelta(days=after))]
    same = p[names_match(p["op_clean"], p["op_clean_c"]) | names_match(p["cl_clean"], p["cl_clean_c"])]
    return p, same


def link_businesses(lic: pd.DataFrame, same: pd.DataFrame, log: list | None = None) -> pd.Series:
    """E2 linking: each cancelled licence -> its closest-in-time same-name successor; chains
    via union-find. Returns business_id per licence (index aligned with lic)."""
    s = same.assign(gap=(same["issued_c"] - same["cancel_date"]).dt.days.abs())
    n_multi_succ = int((s.groupby("licence_no").size() > 1).sum())
    s = s.sort_values(["licence_no", "gap", "issued_c", "licence_no_c"]).drop_duplicates("licence_no")
    n_multi_pred = int((s.groupby("licence_no_c").size() > 1).sum())
    if log is not None:
        log.append(f"  cancelled licences with >1 same-name candidate (closest linked): {n_multi_succ}")
        log.append(f"  successors claimed by >1 predecessor (all merged into one business): {n_multi_pred}")
    parent = {k: k for k in lic["licence_no"]}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(s["licence_no"], s["licence_no_c"]):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    roots = lic["licence_no"].map(find)
    # business_id = licence number of the chain's first licence (stable, readable)
    first = (lic.assign(r=roots).sort_values(["issued", "licence_no"])
             .drop_duplicates("r").set_index("r")["licence_no"])
    return roots.map(first).rename("business_id"), s


def build_businesses(lic: pd.DataFrame, anyp: pd.DataFrame, snap: pd.Timestamp) -> pd.DataFrame:
    lic = lic.sort_values(["issued", "licence_no"])
    g = lic.groupby("business_id")
    first = g.head(1).set_index("business_id")
    b = pd.DataFrame({
        "licence_no": first["licence_no"], "opening_date": first["issued"],
        "n_licences": g.size(), "all_cancelled": g["cancel_date"].apply(lambda s: s.notna().all()),
        "max_cancel": g["cancel_date"].max(),
    })
    b["last_cancel_date"] = b["max_cancel"].where(b["all_cancelled"])
    cutoff = snap - pd.Timedelta(days=STILL_OPEN_DAYS)
    seen = b["last_cancel_date"].notna() & (b["last_cancel_date"] <= cutoff)
    b["e2_exit"] = seen.astype(int)
    b["exit_date"] = b["last_cancel_date"].where(seen)
    b["exit_year"] = exit_year(b["opening_date"], b["exit_date"])
    b["e1_exit_last"] = b["all_cancelled"].astype(int)
    # E3 for the last licence: no food licence at all at the building in its window
    last = lic[lic["cancel_date"].notna()].sort_values("cancel_date").groupby("business_id").tail(1)
    last = last.set_index("business_id")["licence_no"]
    has_any = set(anyp["licence_no"])
    no_food = ~b.index.to_series().map(last).isin(has_any)
    b["e3_exit_last"] = (seen & no_food).astype(int)
    return b.drop(columns=["all_cancelled", "max_cancel"])


def main() -> None:
    snap = snapshot_date()
    rep = [f"F0 report  (SNAPSHOT_DATE {snap.date()})",
           f"E2 settings: window -{WINDOW_BEFORE_DAYS}/+{WINDOW_AFTER_DAYS} days, name match = {NAME_MATCH}",
           ""]

    raw = pd.read_csv(RAW / "business_licences" / "business_licences.csv", dtype=str)
    rep.append(f"licence file rows: {len(raw)}")
    raw["issued"] = pd.to_datetime(raw["Issued"], errors="coerce")
    raw["cancel_date"] = pd.to_datetime(raw["Cancel Date"], errors="coerce")

    food = raw[raw["Category"].isin(FOOD_CATEGORIES)].copy()
    rep.append(f"food categories used: {sorted(food['Category'].unique())}")
    rep.append(f"food licence rows: {len(food)}  (mobile categories excluded: "
               f"{int(raw['Category'].isin(MOBILE_CATEGORIES).sum())} rows)")
    bad_cancel = food["cancel_date"] < food["issued"]
    future = (food["issued"] > snap) | (food["cancel_date"] > snap) | food["issued"].isna()
    city = food["Licence Address Line 2"].fillna("").str.upper()
    outside = ~city.str.startswith("TORON")
    rep.append(f"dropped: cancel before issue {int(bad_cancel.sum())}, future/missing dates "
               f"{int((future & ~bad_cancel).sum())}, address outside Toronto {int((outside & ~bad_cancel & ~future).sum())}")
    food = food[~bad_cancel & ~future & ~outside].copy()
    rep.append(f"food licences kept: {len(food)}")

    food["licence_no"] = food["Licence No."].str.strip()
    food["category"] = food["Category"]
    food["op_clean"] = food["Operating Name"].map(clean_name)
    food["cl_clean"] = food["Client Name"].map(clean_name)
    food["address_clean"] = food["Licence Address Line 1"].map(clean_address)
    food["ward"] = pd.to_numeric(food["Ward"], errors="coerce").astype("Int64")

    # ---- geocode every food licence ----
    ap = load_address_points()
    ds_log: list[str] = []
    ds_xy = dinesafe_address_xy(load_dinesafe(ds_log))
    geo = Geocoder(ap, ds_xy).geocode(food["address_clean"], food["ward"].astype(float))
    food = pd.concat([food, geo], axis=1)
    food["building_key"] = building_key(food, food["address_clean"])

    rep += ["", "GEOCODING (all food licences)"]
    rep.append(food["geocode_method"].value_counts().to_string())
    m_any = food["geocode_method"] != "unmatched"
    rep.append(f"matched_exact rate: {food['matched_exact'].mean():.3%}; any coordinates: {m_any.mean():.3%}")
    ex = food[food["geocode_method"] == "exact"]
    rep.append(f"licence Ward == Address Point ward among exact matches: {(ex['ward'] == ex['ap_ward']).mean():.1%}")

    # ---- link into businesses (E2) ----
    anyp, same = find_successors(food)
    rep += ["", "E2 LINKING"]
    canc = food["cancel_date"].notna()
    rep.append(f"cancelled food licences: {int(canc.sum())}")
    rep.append(f"  with any food licence at same building in window: {anyp['licence_no'].nunique() / canc.sum():.1%}  (earlier check ~58%)")
    rep.append(f"  with same operating or client name in window:     {same['licence_no'].nunique() / canc.sum():.1%}  (earlier check ~20%)")
    food["business_id"], links = link_businesses(food, same, rep)

    biz = build_businesses(food, anyp, snap)
    first = food.set_index("licence_no")
    for c in ["category", "address_clean", "address_point_id", "building_key", "x_2952", "y_2952",
              "lat", "lon", "ward", "geocode_method", "matched_exact"]:
        biz[c] = biz["licence_no"].map(first[c])
    biz["business_id"] = biz.index
    biz["split"] = split_for(biz["opening_date"])

    rep.append(f"businesses (all years): {len(biz)}; multi-licence: {(biz['n_licences'] > 1).mean():.1%}")

    main = (biz["opening_date"] >= OPEN_FROM) & (biz["opening_date"] <= OPEN_TO)
    prod = (biz["opening_date"] >= PROD_FROM) & (biz["opening_date"] <= PROD_TO)
    op = biz[main | prod].copy()
    op = op[OPEN_COLS].sort_values(["opening_date", "licence_no"]).reset_index(drop=True)

    # ---- checks ----
    assert not op.duplicated(["licence_no", "opening_date"]).any(), "duplicate opening key"
    assert food["business_id"].notna().all()
    pre = food[food["issued"] < OPEN_FROM]["business_id"]
    assert not op["business_id"].isin(pre).any(), "opening contains a pre-2010 licence"

    op_all = op
    op = op_all[op_all["split"] != "production"]          # the report's main figures stay 2010-2019
    rep += ["", f"OPENINGS 2010-2019: {len(op)}  (proposal, earlier definition: 24,559)"]
    rep.append("per year: " + op["opening_date"].dt.year.value_counts().sort_index().to_string().replace("\n", "; "))
    rep.append("per split: " + op["split"].value_counts().to_string().replace("\n", "; "))
    rep.append("category: " + op["category"].value_counts().to_string().replace("\n", "; "))
    rep.append(f"multi-licence businesses among openings: {(op['n_licences'] > 1).mean():.1%}")
    rep.append(f"E2 exits: {op['e2_exit'].mean():.1%}; E1: {op['e1_exit_last'].mean():.1%}; E3: {op['e3_exit_last'].mean():.1%}")
    rep.append("exit_year distribution: " + op["exit_year"].value_counts().sort_index().to_string().replace("\n", "; "))
    rep += ["", "GEOCODING (openings)"]
    rep.append(op["geocode_method"].value_counts().to_string())
    rep.append(f"matched_exact: {op['matched_exact'].mean():.2%}; with coordinates: {op['x_2952'].notna().mean():.2%}")
    rep.append("coordinate rate by year: " + op.groupby(op["opening_date"].dt.year)["x_2952"]
               .apply(lambda s: f"{s.notna().mean():.1%}").to_string().replace("\n", "; "))
    rep.append("coordinate rate by ward: " + op.groupby("ward")["x_2952"]
               .apply(lambda s: f"{s.notna().mean():.1%}").to_string().replace("\n", "; "))
    um = op[op["x_2952"].isna()]
    rep.append(f"unmatched openings: {len(um)}; sample addresses: {um['address_clean'].head(15).tolist()}")
    rep.append("missing values per column:\n" + op.isna().sum().to_string())
    rep += ["", "DineSafe load (for fallback 3):"] + ds_log
    rep.append(f"building keys: AP (Address Point root) {food['building_key'].str.startswith('AP').mean():.1%}, text {food['building_key'].str.startswith('TXT').mean():.1%}")
    rep.append(f"licences whose building root differs from the matched point (mall/property grouping, D5): "
               f"{(food['building_root'].notna() & (food['building_root'] != food['address_point_id'])).sum()}")

    pr = op_all[op_all["split"] == "production"]
    rep += ["", f"PRODUCTION COHORT (evaluation only, decision A11): openings {PROD_FROM.date()}..{PROD_TO.date()}: {len(pr)}"]
    rep.append("per year: " + pr["opening_date"].dt.year.value_counts().sort_index().to_string().replace("\n", "; "))
    rep.append(f"E2 exits by snapshot: {pr['e2_exit'].mean():.1%}; with coordinates: {pr['x_2952'].notna().mean():.2%}")

    FEAT.mkdir(parents=True, exist_ok=True)
    op_all.to_csv(FEAT / "f0_openings.csv", index=False, date_format="%Y-%m-%d")
    food[LIC_COLS].sort_values(["issued", "licence_no"]).to_csv(
        FEAT / "f0_licences.csv", index=False, date_format="%Y-%m-%d")
    write_report("f0_report.txt", rep)
    print("\n".join(rep))


if __name__ == "__main__":
    main()
