"""F8: DineSafe inspections at the building before the opening date (sensitivity feature, D7).

Output: data/features/f8_dinesafe.csv, f8_survivor_check.txt, f8_report.txt

Notes
- DineSafe has no licence number: matching is by building (Address Point root key) or,
  for DineSafe addresses that did not match an Address Point, by coordinates within 25 m.
- `dinesafe_matched` = building appears in DineSafe at ANY date (CLAUDE.md definition). It uses
  information from after the opening date, so it is a coverage flag, not a model input.
- `Min. Inspections Per Year` is not used.
"""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CRS_M, FEAT, Geocoder, building_key, clean_address, clean_name,  # noqa: E402
                    load_address_points, load_dinesafe, write_report)

COORD_MATCH_M = 25
OUT_COLS = ["licence_no", "opening_date", "n_insp_prior3y", "n_insp_prior5y", "any_insp_prior",
            "dinesafe_matched"]


def geocode_dinesafe(ds: pd.DataFrame, ap: pd.DataFrame) -> pd.DataFrame:
    ds = ds.copy()
    ds["address_clean"] = ds["address"].map(clean_address)
    geo = Geocoder(ap).geocode(ds["address_clean"])
    ds["geocode_method"] = geo["geocode_method"].values
    ds["building_key"] = building_key(geo, ds["address_clean"])
    ok = ds["lat"].between(43.5, 43.9) & ds["lon"].between(-79.7, -79.0)
    pts = gpd.GeoSeries(gpd.points_from_xy(ds["lon"], ds["lat"]), crs="EPSG:4326").to_crs(CRS_M)
    ds["x_2952"] = np.where(ok, pts.x, np.nan)
    ds["y_2952"] = np.where(ok, pts.y, np.nan)
    return ds


def coord_links(pts: pd.DataFrame, ds_txt: pd.DataFrame, radius: float = COORD_MATCH_M) -> pd.DataFrame:
    """Pairs (point row id, DineSafe text building_key) within radius metres."""
    p = pts[pts["x_2952"].notna()]
    loc = ds_txt.dropna(subset=["x_2952"]).groupby("building_key")[["x_2952", "y_2952"]].median().reset_index()
    if p.empty or loc.empty:
        return pd.DataFrame(columns=["rid", "ds_key"])
    a = gpd.GeoDataFrame({"rid": p["rid"].values},
                         geometry=gpd.points_from_xy(p["x_2952"], p["y_2952"]).buffer(radius), crs=CRS_M)
    b = gpd.GeoDataFrame({"ds_key": loc["building_key"].values},
                         geometry=gpd.points_from_xy(loc["x_2952"], loc["y_2952"]), crs=CRS_M)
    j = gpd.sjoin(a, b, how="inner", predicate="contains")
    return j[["rid", "ds_key"]].drop_duplicates()


def match_keys(op: pd.DataFrame, ds: pd.DataFrame) -> pd.DataFrame:
    """(rid, ds_key) pairs: same building_key, plus coordinate matches to unmatched DineSafe addresses."""
    ds_keys = set(ds["building_key"])
    a = op.loc[op["building_key"].isin(ds_keys), ["rid", "building_key"]].rename(columns={"building_key": "ds_key"})
    ds_txt = ds[ds["building_key"].str.startswith("TXT:")]
    b = coord_links(op, ds_txt)
    return pd.concat([a, b], ignore_index=True).drop_duplicates()


def count_prior(op: pd.DataFrame, ds: pd.DataFrame, links: pd.DataFrame) -> pd.DataFrame:
    """Counts of distinct inspections with inspection_date < opening_date (AS-OF RULE)."""
    insp = ds[["building_key", "inspection_date"]].rename(columns={"building_key": "ds_key"})
    # an opening may link to several ds keys; inspections are distinct rows of ds (index)
    insp = insp.reset_index().rename(columns={"index": "insp_row"})
    p = links.merge(insp, on="ds_key").drop_duplicates(["rid", "insp_row"])
    p = p.merge(op[["rid", "opening_date"]], on="rid")
    d = p["opening_date"]
    prior = p[p["inspection_date"] < d]
    w3 = prior["inspection_date"] >= d.loc[prior.index] - pd.DateOffset(years=3)
    w5 = prior["inspection_date"] >= d.loc[prior.index] - pd.DateOffset(years=5)
    out = op[["rid"]].copy()
    out["n_insp_prior3y"] = out["rid"].map(prior[w3].groupby("rid").size()).fillna(0).astype(int)
    out["n_insp_prior5y"] = out["rid"].map(prior[w5].groupby("rid").size()).fillna(0).astype(int)
    out["any_insp_prior"] = out["rid"].isin(prior["rid"]).astype(int)
    out["dinesafe_matched"] = out["rid"].isin(links["rid"]).astype(int)
    return out, prior


def main() -> None:
    log: list[str] = []
    ap = load_address_points()
    ds = geocode_dinesafe(load_dinesafe(log), ap)
    op = pd.read_csv(FEAT / "f0_openings.csv", parse_dates=["opening_date"], dtype={"licence_no": str})
    op["rid"] = np.arange(len(op))
    links = match_keys(op, ds)

    # Counting in chunks keeps the opening x inspection pair table small for big malls.
    outs, n_prior_rows, max_bad = [], 0, 0
    for chunk in np.array_split(op["rid"].values, 20):
        o = op[op["rid"].isin(chunk)]
        r, prior = count_prior(o, ds, links[links["rid"].isin(chunk)])
        max_bad += int((prior["inspection_date"] >= prior["opening_date"]).sum())
        n_prior_rows += len(prior)
        outs.append(r)
    res = pd.concat(outs)
    assert max_bad == 0, "inspection on/after opening date counted"
    out = op.merge(res, on="rid")[OUT_COLS]
    assert len(out) == len(op) and not out.duplicated(["licence_no", "opening_date"]).any()

    rep = ["F8 report (sensitivity feature only, D7)", "", "DineSafe sources:"] + log
    rep += [f"inspection date range: {ds['inspection_date'].min().date()} .. {ds['inspection_date'].max().date()}",
            "DineSafe address geocoding (per inspection):", ds["geocode_method"].value_counts().to_string(),
            f"distinct DineSafe buildings: {ds['building_key'].nunique()}", "",
            f"openings: {len(out)}",
            f"dinesafe_matched (building in DineSafe at any date): {out['dinesafe_matched'].mean():.1%}",
            f"  via building key {op['building_key'].isin(set(ds['building_key'])).mean():.1%}; "
            f"coordinate-only links: {(~links['ds_key'].str.startswith('AP')).sum()} pairs",
            f"any_insp_prior: {out['any_insp_prior'].mean():.1%}",
            f"n_insp_prior3y: mean {out['n_insp_prior3y'].mean():.2f}, median {out['n_insp_prior3y'].median():.0f}, max {out['n_insp_prior3y'].max()}",
            f"n_insp_prior5y: mean {out['n_insp_prior5y'].mean():.2f}, median {out['n_insp_prior5y'].median():.0f}, max {out['n_insp_prior5y'].max()}",
            "any_insp_prior by opening year: " + out.groupby(out["opening_date"].dt.year)["any_insp_prior"]
            .mean().map("{:.1%}".format).to_string().replace("\n", "; "),
            f"counted (opening, inspection) pairs: {n_prior_rows}; pairs dated on/after opening: {max_bad}",
            ]
    write_report("f8_report.txt", rep)
    out.to_csv(FEAT / "f8_dinesafe.csv", index=False, date_format="%Y-%m-%d")

    # ---- survivor check ----
    lic = pd.read_csv(FEAT / "f0_licences.csv", parse_dates=["issued", "cancel_date"], dtype={"licence_no": str})
    lic["rid"] = np.arange(len(lic))
    short = lic["cancel_date"].notna() & ((lic["cancel_date"] - lic["issued"]).dt.days <= 730)
    active = lic["cancel_date"].isna()
    llinks = match_keys(lic, ds)
    bmatch = lic["rid"].isin(llinks["rid"])
    # stricter: same building AND same cleaned operating name as a DineSafe establishment
    raw = pd.read_csv(Path(FEAT).parents[0] / "raw" / "business_licences" / "business_licences.csv",
                      dtype=str, usecols=["Licence No.", "Operating Name"])
    nm = dict(zip(raw["Licence No."].str.strip(), raw["Operating Name"].map(clean_name)))
    lic["op_clean"] = lic["licence_no"].map(nm)
    ds_names = ds.assign(n=ds["name"].map(clean_name))[["building_key", "n"]].drop_duplicates()
    ln = llinks.merge(lic[["rid", "op_clean"]], on="rid").merge(
        ds_names.rename(columns={"building_key": "ds_key"}), on="ds_key")
    nmatch = lic["rid"].isin(ln.loc[ln["op_clean"] == ln["n"], "rid"])
    sv = ["F8 survivor check: does DineSafe keep closed businesses?", "",
          f"licences cancelled within 2 years of issue: {int(short.sum())}",
          f"licences still active (no cancel date): {int(active.sum())}", "",
          "Building-level match (any DineSafe record at the same building / within 25 m):",
          f"  cancelled within 2y: {bmatch[short].mean():.1%}   active: {bmatch[active].mean():.1%}",
          "Name-level match (same building AND same cleaned operating name):",
          f"  cancelled within 2y: {nmatch[short].mean():.1%}   active: {nmatch[active].mean():.1%}",
          "", "Project guide: 3.3% (cancelled within 2y) vs 60.7% (active).",
          "The name-level match is the closer analogue of the guide's licence-to-record match.",
          "Building-level matches are high for both groups because a building often hosts other",
          "food premises that DineSafe still lists; this is why F8 describes the unit's history,",
          "not the business itself."]
    write_report("f8_survivor_check.txt", sv)
    print("\n".join(rep + [""] + sv))


if __name__ == "__main__":
    main()
