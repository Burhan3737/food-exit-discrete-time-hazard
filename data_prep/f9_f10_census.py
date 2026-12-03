"""F9 population density and F10 income rank + renter share for each opening.

Ported from docs/provenance/F9_F10_F11_features.ipynb (sections 4-6, 8). Only the inputs
changed: rows and dates come from F0 (one row per business opening) and the 140-model
neighbourhood comes from F7, so every feature describes the same point. The census logic
is unchanged:
  * census rows are read by `_id` and their label is asserted;
  * median household total income is interpolated inside the income brackets and ranked
    within the census year (1 = poorest, 140 = richest);
  * the 2016 land area is used for every census year (same boundaries; three 2006 values
    are wrong);
  * as-of rule: the census used is the last one whose as-of date is before the opening.

Output: data/features/f9_f10_census.csv (+ f9_f10_report.txt)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CRS_M, FEAT, RAW, ROOT, write_report  # noqa: E402

# --- Census rule ---------------------------------------------------------------------------
# Census Day of each census. An opening uses the last census whose as-of date is strictly
# before the opening date. The team may switch to release dates (stricter: 2016 income was
# released in 2017); to do that, point CENSUS_ASOF at a {year: release date} mapping.
CENSUS_DAY = {2006: pd.Timestamp("2006-05-16"), 2011: pd.Timestamp("2011-05-10"),
              2016: pd.Timestamp("2016-05-10")}
CENSUS_ASOF = CENSUS_DAY

N_NBHD = 140
PROFILES = RAW / "neighbourhood_profiles"
OLD_OUTPUT = (ROOT.parent / "projectImplementation" / "01_feature_extraction_F9_F10_F11"
              / "output" / "features_F9_F10_F11.csv")
OUT_COLS = ["licence_no", "opening_date", "census_year", "pop_density", "income_rank",
            "income_pctile", "renter_share"]

# Census rows used, by `_id` with the expected label text (asserted on read).
ROWS = {
    2006: dict(population=(2, "Population, 2006"), land_km2=(4, "Land area"),
               households=(1174, "by housing tenure"), renters=(1176, "Rented")),
    2011: dict(population=(1, "Population, 2011"), land_km2=(7, "Land area"),
               households=(1304, "by tenure"), renters=(1306, "Renter")),
    2016: dict(population=(3, "Population, 2016"), land_km2=(9, "Land area"),
               households=(1628, "by tenure"), renters=(1630, "Renter")),
}
# Household total income: (total row _id, bracket row _ids in income order). In 2016 four
# bracket rows sit elsewhere in the file (1022, 1029, 1036, 269) and 1053 is a subtotal.
INCOME = {
    2006: (564, list(range(565, 576))),
    2011: (727, list(range(728, 741))),
    2016: (1038, [1039, 1040, 1041, 1022] + list(range(1042, 1053)) + [1029, 1036, 269, 1054]),
}
# Published City medians (checks only) and the 2011 NHS neighbourhood medians.
PUBLISHED_CITY_MEDIAN = {2006: (576, "Median household income"),
                         2011: (756, "Median household total income"),
                         2016: (1019, "Median total income of households")}
PUBLISHED_DENSITY_2016 = (8, "Population density per square kilometre")


# --- Pure logic (unit-tested) --------------------------------------------------------------
def census_year_for(d, asof: dict = CENSUS_ASOF):
    """Last census whose as-of date is strictly before `d`; NaN if none."""
    if pd.isna(d):
        return np.nan
    ok = [y for y, day in asof.items() if day < pd.Timestamp(d)]
    return max(ok) if ok else np.nan


def bracket_bounds(label: str) -> tuple[int, int | None]:
    """'Under $5,000' -> (0, 5000); '$10,000 to $19,999' -> (10000, 20000); '$100,000 and over' -> (100000, None)."""
    nums = [int(x.replace(",", "")) for x in re.findall(r"\$([\d,]+)", label)]
    if label.strip().lower().startswith("under"):
        return 0, nums[0]
    if "over" in label.lower():
        return nums[0], None
    return nums[0], nums[1] + 1


def median_from_brackets(counts, bounds) -> tuple[float, bool]:
    """Median by linear interpolation inside the bracket holding the middle household.
    Returns (median, top_coded); top_coded when the middle household is in the open top bracket."""
    counts = np.asarray(counts, dtype=float)
    half, cum = counts.sum() / 2, 0.0
    for c, (lo, hi) in zip(counts, bounds):
        if cum + c >= half:
            if hi is None:
                return float(lo), True
            return lo + (half - cum) / c * (hi - lo), False
        cum += c
    raise ValueError("empty brackets")


def to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", "").str.replace("%", "").str.strip(),
                         errors="coerce")


# --- Census profiles -----------------------------------------------------------------------
class Profiles:
    """The three 140-model profiles; `row()` fetches one row by `_id` and asserts its label."""

    def __init__(self, folder: Path = PROFILES):
        self.p = {}
        for y in (2006, 2011, 2016):
            df = pd.read_csv(folder / f"neighbourhood-profiles-{y}-140-model.csv",
                             encoding="utf-8" if y == 2016 else "latin-1", low_memory=False).set_index("_id")
            label = "Characteristic" if y == 2016 else "Attribute"
            hoods = [c for c in df.columns if c not in ("Category", "Topic", "Data Source", label, "City of Toronto")]
            assert len(hoods) == N_NBHD, (y, len(hoods))
            self.p[y] = (df, label, hoods)

    def label(self, year: int, _id: int) -> str:
        df, label, _ = self.p[year]
        return str(df.loc[_id, label]).strip()

    def row(self, year: int, _id: int, expect: str, city: bool = False) -> pd.Series:
        df, label, hoods = self.p[year]
        found = self.label(year, _id)
        assert expect.lower() in found.lower(), f'{year} _id {_id}: expected "{expect}", found "{found}"'
        return to_num(df.loc[_id, ["City of Toronto"] if city else hoods])


def build_census(pr: Profiles, polygons: gpd.GeoDataFrame | None, rep: list[str]) -> pd.DataFrame:
    """One row per (nbhd_id, census_year): population, land_km2, pop_density, renter_share,
    income_median_est, income_topcoded, income_rank, income_pctile."""
    num_by_name = pr.row(2016, 1, "Neighbourhood Number").astype(int)
    for y in (2006, 2011):
        assert set(pr.p[y][2]) == set(num_by_name.index), f"{y} names differ from 2016"
    assert set(num_by_name) == set(range(1, N_NBHD + 1))

    parts = []
    for y, items in ROWS.items():
        t = pd.DataFrame({k: pr.row(y, *v) for k, v in items.items()})
        t["nbhd_id"] = t.index.map(num_by_name)
        t["nbhd_name"] = t.index
        t["census_year"] = y
        parts.append(t.reset_index(drop=True))
    census = pd.concat(parts, ignore_index=True)

    land_2016 = census.loc[census["census_year"] == 2016].set_index("nbhd_id")["land_km2"]
    off = census[(census["land_km2"] / census["nbhd_id"].map(land_2016) - 1).abs() > 0.05]
    rep.append("land area differing from 2016 by >5% (2016 value used for every year):")
    for r in off.itertuples():
        rep.append(f"  {r.census_year} nbhd {r.nbhd_id:3d} {r.nbhd_name}: {r.land_km2:.2f} vs 2016 {land_2016[r.nbhd_id]:.2f} km2")
    census["land_km2"] = census["nbhd_id"].map(land_2016)
    census["pop_density"] = census["population"] / census["land_km2"]
    census["renter_share"] = census["renters"] / census["households"]
    assert census[["population", "land_km2", "households", "renters"]].notna().all().all()

    if polygons is not None:
        chk = census.merge(polygons[["nbhd_id", "polygon_km2"]], on="nbhd_id")
        rel = (chk["land_km2"] / chk["polygon_km2"] - 1).abs()
        worst = chk.loc[rel.idxmax()]
        rep.append(f"census land area vs polygon area (EPSG:2952): relative difference median {rel.median():.3f}, "
                   f"max {rel.max():.3f} ({worst['nbhd_name']}: {worst['land_km2']:.2f} vs {worst['polygon_km2']:.2f} km2)")

    rep.append("")
    rep.append("CHECK population: sum of neighbourhoods vs City of Toronto row")
    for y in ROWS:
        s = int(census.loc[census["census_year"] == y, "population"].sum())
        c = int(pr.row(y, ROWS[y]["population"][0], ROWS[y]["population"][1], city=True).iloc[0])
        rep.append(f"  {y}: {s:,} vs {c:,}  (diff {s - c:+,}, {s / c - 1:+.2%})")
    pub16 = pr.row(2016, *PUBLISHED_DENSITY_2016).rename(index=num_by_name)
    ours16 = census[census["census_year"] == 2016].set_index("nbhd_id")["pop_density"]
    rep.append(f"CHECK 2016 density vs published density (_id 8): max abs diff "
               f"{(ours16 - pub16).abs().max():.1f} people/km2")

    # F10 income
    rep.append("")
    rows = []
    for y, (total_id, ids) in INCOME.items():
        df, label, hoods = pr.p[y]
        bounds = [bracket_bounds(df.loc[i, label]) for i in ids]
        assert all(b[0] == a[1] for a, b in zip(bounds, bounds[1:])), f"{y}: brackets not contiguous: {bounds}"
        counts = pd.DataFrame({i: to_num(df.loc[i, hoods + ["City of Toronto"]]) for i in ids})
        total = to_num(df.loc[total_id, hoods + ["City of Toronto"]])
        gap = (counts.sum(axis=1) - total).abs()
        rep.append(f"{y}: {len(ids)} income brackets ${bounds[0][0]:,} to ${bounds[-1][0]:,}+; "
                   f"brackets vs total row: max difference {gap.max():.0f} households (census rounding)")
        for name, r in counts.iterrows():
            med, top = median_from_brackets(r.to_numpy(), bounds)
            rows.append(dict(census_year=y, name=name, income_median_est=med, income_topcoded=top,
                             top_share=r.iloc[-1] / r.sum()))
    income = pd.DataFrame(rows)

    city = income[income["name"] == "City of Toronto"].set_index("census_year")["income_median_est"]
    rep.append("CHECK City median: interpolated vs published")
    for y, (i, lab) in PUBLISHED_CITY_MEDIAN.items():
        pub = pr.row(y, i, lab, city=True).iloc[0]
        rep.append(f"  {y}: {city[y]:,.0f} vs {pub:,.0f}  ({city[y] / pub - 1:+.2%})")
    income = income[income["name"] != "City of Toronto"].copy()
    nhs = pr.row(2011, 756, "Median household total income")
    i11 = income[income["census_year"] == 2011].set_index("name")["income_median_est"]
    rep.append(f"CHECK 2011 Spearman(our estimate, NHS median) = {i11.rank().corr(nhs.loc[i11.index].rank()):.4f}")
    rep.append(f"top-coded neighbourhoods by year: {income.groupby('census_year')['income_topcoded'].sum().to_dict()}")

    income["nbhd_id"] = income["name"].map(num_by_name)
    income["sort_key"] = income["income_median_est"] + income["top_share"]   # share < 1 dollar: ties only
    income["income_rank"] = income.groupby("census_year")["sort_key"].rank(method="first").astype(int)
    income["income_pctile"] = income["income_rank"] / N_NBHD
    census = census.merge(income[["nbhd_id", "census_year", "income_median_est", "income_topcoded",
                                  "income_rank", "income_pctile"]],
                          on=["nbhd_id", "census_year"], validate="one_to_one")
    w = census.pivot(index="nbhd_id", columns="census_year", values="income_rank")
    rep.append("income rank correlation between census years (Spearman):")
    rep += ["  " + ln for ln in w.rank().corr().round(3).to_string().splitlines()]
    assert len(census) == 3 * N_NBHD
    return census


def load_polygons() -> gpd.GeoDataFrame | None:
    path = RAW / "neighbourhoods_140" / "neighbourhoods_140_4326.geojson"
    if not path.exists():
        return None
    n = gpd.read_file(path).to_crs(CRS_M)
    n["nbhd_id"] = n["AREA_SHORT_CODE"].astype(int)
    n["polygon_km2"] = n.area / 1e6
    return n[["nbhd_id", "polygon_km2"]]


# --- Openings ------------------------------------------------------------------------------
def compute(op: pd.DataFrame, f7: pd.DataFrame, census: pd.DataFrame) -> pd.DataFrame:
    """One row per opening: census_year from the date, census values via F7's nbhd140_id."""
    out = op[["licence_no", "opening_date"]].merge(
        f7[["licence_no", "opening_date", "nbhd140_id"]], on=["licence_no", "opening_date"],
        how="left", validate="one_to_one")
    out["census_year"] = out["opening_date"].map(census_year_for).astype("Int64")
    out["nbhd140_id"] = pd.to_numeric(out["nbhd140_id"]).astype("Int64")
    vals = census[["nbhd_id", "census_year", "pop_density", "income_rank", "income_pctile", "renter_share"]]
    vals = vals.assign(nbhd_id=vals["nbhd_id"].astype("Int64"), census_year=vals["census_year"].astype("Int64"))
    out = out.merge(vals, left_on=["nbhd140_id", "census_year"], right_on=["nbhd_id", "census_year"],
                    how="left", validate="many_to_one")
    out["income_rank"] = out["income_rank"].astype("Int64")
    assert len(out) == len(op)
    return out[OUT_COLS + ["nbhd140_id"]]


def compare_old(out: pd.DataFrame, rep: list[str]) -> None:
    rep += ["", "COMPARISON WITH THE NOTEBOOK OUTPUT (features_F9_F10_F11.csv, provisional geocode)"]
    if not OLD_OUTPUT.exists():
        rep.append(f"  old output not found at {OLD_OUTPUT}; not compared")
        return
    old = pd.read_csv(OLD_OUTPUT, dtype={"licence_no": str}, parse_dates=["opening_date"])
    m = out.merge(old, on="licence_no", how="left", suffixes=("", "_old"), indicator=True)
    found = m["_merge"] == "both"
    rep.append(f"  openings: {len(out):,}; licence_no found in old file: {found.sum():,} ({found.mean():.2%})")
    m = m[found]
    rep.append(f"  same opening_date: {(m['opening_date'] == m['opening_date_old']).mean():.2%}")
    rep.append(f"  identical census_year: {(m['census_year'] == m['census_year_old']).mean():.2%}")
    both_nb = m["nbhd140_id"].notna() & m["nbhd_id"].notna()
    rep.append(f"  neighbourhood present: new {m['nbhd140_id'].notna().sum():,}, old {m['nbhd_id'].notna().sum():,}, "
               f"both {both_nb.sum():,}; new only {(m['nbhd140_id'].notna() & m['nbhd_id'].isna()).sum()}, "
               f"old only {(m['nbhd140_id'].isna() & m['nbhd_id'].notna()).sum()}")
    same_nb = both_nb & (m["nbhd140_id"] == m["nbhd_id"])
    rep.append(f"  old nbhd_id == F7 nbhd140_id: {same_nb.sum():,} of {both_nb.sum():,} ({same_nb.sum() / both_nb.sum():.2%})")
    both_v = m["income_rank"].notna() & m["income_rank_old"].notna()
    same_rank = both_v & (m["income_rank"] == m["income_rank_old"])
    rep.append(f"  identical income_rank: {same_rank.sum():,} of {both_v.sum():,} ({same_rank.sum() / both_v.sum():.2%})")
    d = (m["pop_density"] - m["pop_density_old"]).abs()[both_v]
    rep.append(f"  |pop_density diff| people/km2: median {d.median():.2f}, mean {d.mean():.1f}, max {d.max():.1f}; "
               f"non-zero (>0.01) {(d > 0.01).sum():,}")
    r = (m["renter_share"] - m["renter_share_old"]).abs()[both_v]
    rep.append(f"  |renter_share diff|: median {r.median():.4f}, max {r.max():.4f}")
    # rows in the same neighbourhood and census year must carry identical values (port check)
    s = same_nb & (m["census_year"] == m["census_year_old"])
    exact = ((m.loc[s, "pop_density"] - m.loc[s, "pop_density_old"]).abs().max(),
             (m.loc[s, "income_rank"] != m.loc[s, "income_rank_old"]).sum(),
             (m.loc[s, "renter_share"] - m.loc[s, "renter_share_old"]).abs().max())
    rep.append(f"  PORT CHECK, same neighbourhood and census year ({s.sum():,} rows): max |pop_density diff| "
               f"{exact[0]:.2e}, income_rank mismatches {exact[1]}, max |renter_share diff| {exact[2]:.2e}")
    assert exact[0] < 1e-6 and exact[1] == 0 and exact[2] < 1e-9, "census values differ for the same (nbhd, year)"
    diff_nb = both_nb & ~same_nb
    if diff_nb.any():
        xy = m.loc[diff_nb]
        f0 = pd.read_csv(FEAT / "f0_openings.csv", dtype={"licence_no": str},
                         usecols=["licence_no", "x_2952", "y_2952", "geocode_method", "address_clean", "ward"]
                         ).set_index("licence_no")
        shift = np.hypot(xy["licence_no"].map(f0["x_2952"]) - xy["x_m"], xy["licence_no"].map(f0["y_2952"]) - xy["y_m"])
        rep.append(f"  neighbourhood disagreements: {diff_nb.sum()}; of which point shift < 50 m "
                   f"(point near a boundary): {(shift < 50).sum()}")
        for i, r in xy.iterrows():
            g = f0.loc[r["licence_no"]]
            rep.append(f"    {r['licence_no']} {g['address_clean']} (licence ward {g['ward']:.0f}, F0 {g['geocode_method']}): "
                       f"old nbhd {int(r['nbhd_id'])} {r['nbhd_name']} -> F7 nbhd {int(r['nbhd140_id'])}; "
                       f"point moved {shift[i]:,.0f} m")
    rep += ["  Causes of differences:",
            "    1. census_year and the per-neighbourhood census table are identical (port check above), so a value "
            "differs only when the neighbourhood differs.",
            "    2. Coverage: F0 places openings the notebook left unmatched (DineSafe fallback, number fixes) -> "
            "'new only'; F0 leaves a few unmatched that the notebook placed (address ranges) -> 'old only'."]
    if diff_nb.any() and (m.loc[diff_nb, "address_raw"] == "4 ELM ST").any():
        rep.append("    3. Disagreements: F0's nearest-number fallback ignores the licence ward, so '4 ELM ST' (ward 11, "
                   "downtown) was matched to '2 Elm St' in York (ward 5), about 11.9 km away. This is an F0 issue; "
                   "the notebook's ward-aware lookup placed it downtown (Bay Street Corridor).")


def main() -> None:
    op = pd.read_csv(FEAT / "f0_openings.csv", dtype={"licence_no": str}, parse_dates=["opening_date"],
                     usecols=["licence_no", "opening_date"])
    f7 = pd.read_csv(FEAT / "f7_region.csv", dtype={"licence_no": str}, parse_dates=["opening_date"])
    assert not op.duplicated(["licence_no", "opening_date"]).any()

    rep = ["F9 / F10 report (census: population density, income rank, renter share)",
           f"census rule: last census with as-of date before the opening; as-of dates "
           f"{ {y: str(d.date()) for y, d in CENSUS_ASOF.items()} }",
           "inputs: F0 openings (rows, dates), F7 nbhd140_id (neighbourhood), Neighbourhood Profiles "
           "2006/2011/2016 140-model", ""]
    pr = Profiles()
    census = build_census(pr, load_polygons(), rep)

    # F7 neighbourhood names must agree with the census profile names for the same number
    f7n = f7.dropna(subset=["nbhd140_id"]).drop_duplicates("nbhd140_id").set_index("nbhd140_id")["nbhd140_name"]
    cn = census[census["census_year"] == 2016].set_index("nbhd_id")["nbhd_name"]
    norm = lambda s: s.str.lower().str.replace(r"[^a-z]", "", regex=True)  # noqa: E731
    f7n.index = f7n.index.astype(int)
    bad = (norm(f7n) != norm(cn.reindex(f7n.index))).sum()
    rep.append(f"CHECK F7 nbhd140_name vs census profile name for the same number: {len(f7n)} compared, {bad} differ")

    out = compute(op, f7, census)

    # leakage: census never after the opening
    yr = out["census_year"].dropna().astype(int)
    assert (yr.map(CENSUS_ASOF) < out.loc[yr.index, "opening_date"]).all(), "census after opening"
    nonb = out["nbhd140_id"].isna()
    assert out.loc[nonb, ["pop_density", "income_rank", "renter_share"]].isna().all().all()
    assert out.loc[~nonb, ["pop_density", "income_rank", "renter_share"]].notna().all().all()

    rep += ["", f"OUTPUT rows: {len(out):,} (F0 openings: {len(op):,})",
            f"without neighbourhood (no F0 coordinates): {nonb.sum()} -> census values NaN",
            "openings per census year by opening year:"]
    ct = pd.crosstab(out["opening_date"].dt.year, out["census_year"])
    rep += ["  " + ln for ln in ct.to_string().splitlines()]
    rep.append("LEAKAGE CHECK passed: every census_year as-of date < opening_date")
    rep.append("distribution:")
    desc = out[["pop_density", "income_rank", "income_pctile", "renter_share"]].astype(float).describe().T.round(3)
    rep += ["  " + ln for ln in desc.to_string().splitlines()]
    sp = out[["pop_density", "income_pctile", "renter_share"]].astype(float).rank().corr().round(2)
    rep.append("Spearman correlations:")
    rep += ["  " + ln for ln in sp.to_string().splitlines()]

    compare_old(out, rep)

    out[OUT_COLS].to_csv(FEAT / "f9_f10_census.csv", index=False, date_format="%Y-%m-%d")
    write_report("f9_f10_report.txt", rep)
    print("\n".join(rep))


if __name__ == "__main__":
    main()
