"""F4 and F5: food businesses open nearby on the opening day, by straight-line distance.

F4 = same food type as the opening (F1 type: EATING_DRINKING or TAKEOUT_RETAIL), counted in
three non-overlapping rings: 0-100 m (distance 0 included), 100-250 m, 250-500 m, plus the
same counts per km2 of ring area so rings of different size are comparable.
F5 = context proxy (team status "needs decision"): businesses of the other food type within
250 m, and TAKEOUT_RETAIL businesses within 250 m whatever the opening's type (the sheet's
literal "retail food" version). Not a direct count of restaurant competitors.

Rules
- AS-OF: a neighbour licence counts on day d only if issued < d and (cancel blank or cancel > d).
- Distinct businesses (business_id), never licences. A business with several open licences
  nearby is placed in the ring of its nearest one, so it is counted once across the rings.
- Excluded: the focal business; every licence in the focal building (building_key); and every
  business F6 already counts for this opening (open in the same building on d), so a business
  is never counted in both F6 and F4/F5.
- Distances in EPSG:2952 metres. Neighbour licences without coordinates are skipped; openings
  without coordinates get empty (NaN) counts.
Output: data/features/f4_same_category.csv, f5_other_category.csv (+ f4_report.txt, f5_report.txt)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FEAT, FOOD_CATEGORIES, write_report  # noqa: E402
from f6_same_address import counted_pairs  # noqa: E402

KEY = ["licence_no", "opening_date"]
RADIUS = 500.0
RINGS = [("0_100m", 0.0, 100.0), ("100_250m", 100.0, 250.0), ("250_500m", 250.0, 500.0)]
RING_AREA_KM2 = {name: np.pi * ((hi / 1000) ** 2 - (lo / 1000) ** 2) for name, lo, hi in RINGS}
F5_RADIUS = 250.0
RETAIL = "TAKEOUT_RETAIL"

N_COLS = [f"n_same_cat_{r}" for r, _, _ in RINGS]
DENS_COLS = [f"dens_same_cat_{r}" for r, _, _ in RINGS]
F4_COLS = KEY + N_COLS + DENS_COLS
F5_COLS = KEY + ["n_other_cat_0_250m", "n_retail_food_0_250m"]
_NEVER = np.iinfo(np.int64).max


def _days(s: pd.Series) -> np.ndarray:
    """Dates as int64 day numbers; blank -> 'never' (far future)."""
    v = pd.to_datetime(s).to_numpy(dtype="datetime64[D]")
    out = v.astype(np.int64)
    out[np.isnat(v)] = _NEVER
    return out


def neighbour_pairs(op: pd.DataFrame, lic: pd.DataFrame, chunk: int = 2000) -> pd.DataFrame:
    """Every (opening, neighbour licence) pair within 500 m that passes the as-of rule and is
    neither the focal business nor in the focal building. Columns: op_pos (row in op),
    lic_pos (row in lic), dist (m)."""
    bus_codes, _ = pd.factorize(pd.concat([op["business_id"], lic["business_id"]], ignore_index=True))
    bkey_codes, _ = pd.factorize(pd.concat([op["building_key"], lic["building_key"]], ignore_index=True))
    n_op = len(op)
    op_bus, lic_bus = bus_codes[:n_op], bus_codes[n_op:]
    op_bkey, lic_bkey = bkey_codes[:n_op], bkey_codes[n_op:]

    lic_xy_all = lic[["x_2952", "y_2952"]].to_numpy(dtype=float)
    lic_has = np.flatnonzero(~np.isnan(lic_xy_all).any(axis=1))
    lic_xy = lic_xy_all[lic_has]
    issued = _days(lic["issued"])
    cancel = _days(lic["cancel_date"])

    op_xy = op[["x_2952", "y_2952"]].to_numpy(dtype=float)
    op_has = np.flatnonzero(~np.isnan(op_xy).any(axis=1))
    op_day = _days(op["opening_date"])

    empty = pd.DataFrame({"op_pos": np.array([], dtype=np.int64), "lic_pos": np.array([], dtype=np.int64),
                          "dist": np.array([], dtype=float)})
    if len(lic_has) == 0 or len(op_has) == 0:
        return empty
    tree = cKDTree(lic_xy)
    parts = []
    for start in range(0, len(op_has), chunk):
        pos = op_has[start:start + chunk]
        hits = tree.query_ball_point(op_xy[pos], r=RADIUS + 1e-6)
        lens = np.fromiter((len(h) for h in hits), dtype=np.int64, count=len(hits))
        if lens.sum() == 0:
            continue
        oi = np.repeat(pos, lens)
        li = lic_has[np.concatenate([np.asarray(h, dtype=np.int64) for h in hits if len(h)])]
        d = np.hypot(lic_xy_all[li, 0] - op_xy[oi, 0], lic_xy_all[li, 1] - op_xy[oi, 1])
        keep = ((d <= RADIUS)
                & (issued[li] < op_day[oi]) & (cancel[li] > op_day[oi])
                & (lic_bus[li] != op_bus[oi]) & (lic_bkey[li] != op_bkey[oi]))
        parts.append(pd.DataFrame({"op_pos": oi[keep], "lic_pos": li[keep], "dist": d[keep]}))
    return pd.concat(parts, ignore_index=True) if parts else empty


def compute(op: pd.DataFrame, lic: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Returns (f4, f5, pairs). pairs = counted (opening, neighbour licence) pairs with dates and
    ids, after all exclusions, for checks and tests."""
    op = op.reset_index(drop=True).assign(type=lambda d: d["category"].map(FOOD_CATEGORIES))
    lic = lic.reset_index(drop=True).assign(type=lambda d: d["category"].map(FOOD_CATEGORIES))

    p = neighbour_pairs(op, lic)
    p = p.assign(
        licence_no=op["licence_no"].to_numpy()[p["op_pos"]],
        opening_date=op["opening_date"].to_numpy()[p["op_pos"]],
        business_id=op["business_id"].to_numpy()[p["op_pos"]],
        building_key=op["building_key"].to_numpy()[p["op_pos"]],
        type=op["type"].to_numpy()[p["op_pos"]],
        licence_no_n=lic["licence_no"].to_numpy()[p["lic_pos"]],
        business_id_n=lic["business_id"].to_numpy()[p["lic_pos"]],
        building_key_n=lic["building_key"].to_numpy()[p["lic_pos"]],
        type_n=lic["type"].to_numpy()[p["lic_pos"]],
        issued=lic["issued"].to_numpy()[p["lic_pos"]],
        cancel_date=lic["cancel_date"].to_numpy()[p["lic_pos"]],
    )

    # businesses F6 already counts for this opening (open in the same building on d)
    f6 = counted_pairs(op, lic)[KEY + ["business_id_n"]].drop_duplicates()
    before = len(p)
    p = (p.merge(f6.assign(_in_f6=True), on=KEY + ["business_id_n"], how="left")
         .loc[lambda d: d["_in_f6"].isna()].drop(columns="_in_f6").reset_index(drop=True))
    p.attrs["dropped_f6_business"] = before - len(p)

    n = len(op)
    has_xy = op[["x_2952", "y_2952"]].notna().all(axis=1).to_numpy()

    def per_opening(s: pd.Series) -> np.ndarray:
        v = np.zeros(n)
        v[s.index.to_numpy()] = s.to_numpy()
        v[~has_xy] = np.nan
        return v

    # F4: same type, each business in the ring of its nearest open licence
    same = p[p["type_n"] == p["type"]]
    nearest = same.groupby(["op_pos", "business_id_n"])["dist"].min().reset_index()
    f4 = op[KEY].copy()
    for (name, lo, hi), col in zip(RINGS, N_COLS):
        in_ring = (nearest["dist"] <= hi) & ((nearest["dist"] > lo) if lo > 0 else True)
        f4[col] = per_opening(nearest[in_ring].groupby("op_pos").size())
    for (name, _, _), ncol, dcol in zip(RINGS, N_COLS, DENS_COLS):
        f4[dcol] = (f4[ncol] / RING_AREA_KM2[name]).round(3)
    f4[N_COLS] = f4[N_COLS].astype("Int64")

    # F5: context proxy within 250 m
    near = p[p["dist"] <= F5_RADIUS]
    f5 = op[KEY].copy()
    f5["n_other_cat_0_250m"] = per_opening(
        near[near["type_n"] != near["type"]].groupby("op_pos")["business_id_n"].nunique())
    f5["n_retail_food_0_250m"] = per_opening(
        near[near["type_n"] == RETAIL].groupby("op_pos")["business_id_n"].nunique())
    f5[F5_COLS[2:]] = f5[F5_COLS[2:]].astype("Int64")
    return f4[F4_COLS], f5[F5_COLS], p


# --- report helpers -------------------------------------------------------------
def describe(s: pd.Series) -> str:
    s = s.dropna().astype(float)
    return (f"mean {s.mean():.2f}, median {s.median():.0f}, p90 {s.quantile(.9):.0f}, "
            f"p99 {s.quantile(.99):.0f}, max {s.max():.0f}, zeros {(s == 0).mean():.1%}")


def by_region(out: pd.DataFrame, cols: list[str], region: pd.DataFrame | None) -> str:
    if region is None:
        return "(f7_region.csv not found)"
    m = out.merge(region, on=KEY, how="left")
    g = m.groupby("former_municipality", dropna=False)[cols].agg(lambda s: s.astype(float).mean())
    g.insert(0, "openings", m.groupby("former_municipality", dropna=False).size())
    core = m.groupby("is_core")[cols].agg(lambda s: s.astype(float).mean())
    core.index = core.index.map({1: "core (Toronto)", 0: "suburbs (other 5)"})
    return g.round(2).to_string() + "\n\n" + core.round(2).to_string()


def top10(out: pd.DataFrame, col: str, op: pd.DataFrame) -> str:
    t = out.merge(op[KEY + ["address_clean"]], on=KEY)
    t = t.sort_values(col, ascending=False, na_position="last").head(10)
    return t[["address_clean", "opening_date", col]].to_string(index=False)


def main() -> None:
    t0 = time.perf_counter()
    op = pd.read_csv(FEAT / "f0_openings.csv", parse_dates=["opening_date"], dtype={"licence_no": str})
    lic = pd.read_csv(FEAT / "f0_licences.csv", parse_dates=["issued", "cancel_date"],
                      dtype={"licence_no": str})
    f4, f5, p = compute(op, lic)
    runtime = time.perf_counter() - t0

    # checks
    for out in (f4, f5):
        assert len(out) == len(op) and not out.duplicated(KEY).any()
    assert (p["issued"] < p["opening_date"]).all()
    assert (p["cancel_date"].isna() | (p["cancel_date"] > p["opening_date"])).all()
    assert (p["business_id_n"] != p["business_id"]).all()
    assert (p["building_key_n"] != p["building_key"]).all()
    assert (p["dist"] <= RADIUS).all()
    no_xy = op[["x_2952", "y_2952"]].isna().any(axis=1)
    assert f4.loc[no_xy, N_COLS].isna().all().all() and f4.loc[~no_xy, N_COLS].notna().all().all()
    # the retail count equals same-type 0-250 m for take-out openings and other-type for eating ones
    typ = op["category"].map(FOOD_CATEGORIES)
    has = ~no_xy
    tr, ed = has & (typ == RETAIL), has & (typ != RETAIL)
    assert (f5.loc[tr, "n_retail_food_0_250m"]
            == f4.loc[tr, "n_same_cat_0_100m"] + f4.loc[tr, "n_same_cat_100_250m"]).all()
    assert (f5.loc[ed, "n_retail_food_0_250m"] == f5.loc[ed, "n_other_cat_0_250m"]).all()

    region_path = FEAT / "f7_region.csv"
    region = (pd.read_csv(region_path, parse_dates=["opening_date"], dtype={"licence_no": str})
              [KEY + ["former_municipality", "is_core"]] if region_path.exists() else None)
    no_region = ("n/a" if region is None else int(
        op.loc[~no_xy, KEY].merge(region, on=KEY, how="left")["former_municipality"].isna().sum()))
    lic_no_xy = int(lic[["x_2952", "y_2952"]].isna().any(axis=1).sum())
    common_lines = [
        f"runtime: {runtime:.1f} s (load + KD-tree + as-of filter + counts)",
        f"openings without coordinates (counts left empty/NaN): {int(no_xy.sum())}",
        f"neighbour licences without coordinates (skipped): {lic_no_xy} of {len(lic)}",
        f"counted (opening, neighbour licence) pairs after all exclusions: {len(p)}",
        f"pairs dropped because F6 already counts that business (open in the focal building): "
        f"{p.attrs['dropped_f6_business']}",
        f"counted pairs at distance 0 m with a different building_key (kept, ring 0-100 m): "
        f"{int((p['dist'] == 0).sum())}",
        f"openings with coordinates but no former_municipality in F7: {no_region}",
        "as-of rule: issued < d and (cancel blank or cancel > d); focal business and focal "
        "building_key excluded; distinct business_id counted.",
    ]

    rep4 = ["F4 report: same food type (F1) businesses open nearby on the opening day",
            f"rows: {len(f4)} (F0 openings: {len(op)})", *common_lines,
            "rings (straight-line, EPSG:2952): 0 <= d <= 100 m; 100 < d <= 250 m; 250 < d <= 500 m; "
            "a business with several open licences is placed in the ring of its nearest one",
            "ring areas km2: " + ", ".join(f"{k} {v:.4f}" for k, v in RING_AREA_KM2.items()), ""]
    for c in N_COLS + DENS_COLS:
        rep4.append(f"{c}: {describe(f4[c])}")
    rep4 += ["", "distribution of n_same_cat (capped display at 20+):"]
    rep4.append(pd.DataFrame({c: f4[c].dropna().astype(int).clip(upper=20).value_counts()
                              for c in N_COLS}).fillna(0).astype(int).sort_index()
                .rename(index={20: "20+"}).to_string())
    rep4 += ["", "means by former municipality:", by_region(f4, N_COLS + DENS_COLS, region)]
    for c in N_COLS:
        rep4 += ["", f"top 10 openings by {c}:", top10(f4, c, op)]

    f5c = F5_COLS[2:]
    rep5 = ["F5 report: food-context proxy within 250 m (team status: needs decision)",
            "Context proxy, not a direct count of restaurant competitors.",
            "n_other_cat_0_250m = businesses of the other F1 food type; "
            "n_retail_food_0_250m = TAKEOUT_RETAIL businesses whatever the opening's type "
            "(the sheet's literal version: equals n_other_cat for eating openings and "
            "n_same_cat 0-250 m for take-out openings).",
            f"rows: {len(f5)} (F0 openings: {len(op)})", *common_lines, ""]
    for c in f5c:
        rep5.append(f"{c}: {describe(f5[c])}")
    for t in ("EATING_DRINKING", RETAIL):
        m = has & (typ == t)
        rep5.append(f"  {t} openings ({int(m.sum())}): "
                    + "; ".join(f"{c} mean {f5.loc[m, c].astype(float).mean():.2f}" for c in f5c))
    rep5 += ["", "means by former municipality:", by_region(f5, f5c, region)]
    for c in f5c:
        rep5 += ["", f"top 10 openings by {c}:", top10(f5, c, op)]

    f4.to_csv(FEAT / "f4_same_category.csv", index=False, date_format="%Y-%m-%d")
    f5.to_csv(FEAT / "f5_other_category.csv", index=False, date_format="%Y-%m-%d")
    write_report("f4_report.txt", rep4)
    write_report("f5_report.txt", rep5)
    print("\n".join(rep4))
    print()
    print("\n".join(rep5))


if __name__ == "__main__":
    main()
