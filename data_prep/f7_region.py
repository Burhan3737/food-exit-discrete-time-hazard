"""F7: former municipality and 140-model neighbourhood for each opening.

Output: data/features/f7_region.csv (+ f7_report.txt)
"""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CRS_M, FEAT, RAW, load_address_points, write_report  # noqa: E402

NEAREST_POINT_M = 100   # DineSafe fallback points sit up to ~75 m from the nearest Address Point (2026-12-03 check)
NEAREST_POLY_M = 100
MUNIS = ["Toronto", "East York", "Etobicoke", "North York", "Scarborough", "York"]
OUT_COLS = ["licence_no", "opening_date", "former_municipality", "is_core", "nbhd140_id",
            "nbhd140_name", "region_flag"]


def tidy_muni(s: pd.Series) -> pd.Series:
    s = s.str.replace(r"^former\s+", "", regex=True, case=False).str.strip().str.title()
    return s.where(s.isin(MUNIS))


def load_nbhd() -> gpd.GeoDataFrame:
    n = gpd.read_file(RAW / "neighbourhoods_140" / "neighbourhoods_140_4326.geojson")
    assert len(n) == 140, f"expected 140 neighbourhoods, got {len(n)}"
    n = n.to_crs(CRS_M)
    n["nbhd140_id"] = n["AREA_SHORT_CODE"].astype(int)
    n["nbhd140_name"] = n["AREA_NAME"].str.replace(r"\s*\(\d+\)\s*$", "", regex=True)
    return n[["nbhd140_id", "nbhd140_name", "geometry"]]


def compute(op: pd.DataFrame, ap: pd.DataFrame, nb: gpd.GeoDataFrame) -> pd.DataFrame:
    op = op.reset_index(drop=True).copy()
    has_xy = op["x_2952"].notna()
    # 1. municipality from the matched Address Point
    muni_map = ap.set_index("ADDRESS_POINT_ID")["MUNICIPALITY_NAME"]
    op["muni"] = tidy_muni(op["address_point_id"].map(muni_map))
    op["muni_nearest"] = False
    # 2. no address point but coordinates: nearest point within NEAREST_POINT_M
    need = op["muni"].isna() & has_xy
    if need.any():
        pts = gpd.GeoDataFrame(op.loc[need, []], geometry=gpd.points_from_xy(
            op.loc[need, "x_2952"], op.loc[need, "y_2952"]), crs=CRS_M)
        apg = gpd.GeoDataFrame(ap[["MUNICIPALITY_NAME"]], geometry=gpd.points_from_xy(
            ap["x_2952"], ap["y_2952"]), crs=CRS_M)
        j = gpd.sjoin_nearest(pts, apg, how="left", max_distance=NEAREST_POINT_M)
        j = j[~j.index.duplicated()]
        op.loc[need, "muni"] = tidy_muni(j["MUNICIPALITY_NAME"])
        op.loc[need, "muni_nearest"] = j["MUNICIPALITY_NAME"].notna()
    op["former_municipality"] = op["muni"]
    op["is_core"] = np.where(op["muni"].isna(), np.nan, (op["muni"] == "Toronto").astype(float))
    op["is_core"] = op["is_core"].astype("Int64")

    # 3. neighbourhood: within, else nearest polygon within 100 m
    op["nbhd140_id"] = pd.NA
    op["nbhd140_name"] = pd.NA
    op["poly_nearest"] = False
    if has_xy.any():
        pts = gpd.GeoDataFrame(op.loc[has_xy, []], geometry=gpd.points_from_xy(
            op.loc[has_xy, "x_2952"], op.loc[has_xy, "y_2952"]), crs=CRS_M)
        w = gpd.sjoin(pts, nb, how="left", predicate="within")
        w = w[~w.index.duplicated()]
        miss = w["nbhd140_id"].isna()
        if miss.any():
            nn = gpd.sjoin_nearest(pts.loc[miss[miss].index], nb, how="left", max_distance=NEAREST_POLY_M)
            nn = nn[~nn.index.duplicated()]
            w.loc[nn.index, ["nbhd140_id", "nbhd140_name"]] = nn[["nbhd140_id", "nbhd140_name"]].values
            op.loc[nn.index[nn["nbhd140_id"].notna()], "poly_nearest"] = True
        op.loc[w.index, "nbhd140_id"] = w["nbhd140_id"]
        op.loc[w.index, "nbhd140_name"] = w["nbhd140_name"]
    op["nbhd140_id"] = pd.to_numeric(op["nbhd140_id"]).astype("Int64")

    op["region_flag"] = np.select(
        [~has_xy, op["poly_nearest"], op["muni_nearest"]],
        ["no_coords", "nearest_polygon", "nearest_point"], default="exact")
    return op[OUT_COLS]


def main() -> None:
    op = pd.read_csv(FEAT / "f0_openings.csv", parse_dates=["opening_date"],
                     dtype={"licence_no": str, "address_point_id": str})
    ap = load_address_points()
    nb = load_nbhd()
    out = compute(op, ap, nb)
    assert len(out) == len(op) and not out.duplicated(["licence_no", "opening_date"]).any()
    nocoord = out["region_flag"] == "no_coords"
    assert out.loc[nocoord, ["former_municipality", "nbhd140_id"]].isna().all().all()

    expected = {"Toronto": 12135, "Scarborough": 3807, "North York": 3546, "Etobicoke": 1974,
                "York": 856, "East York": 581}
    cnt = out["former_municipality"].value_counts()
    rep = ["F7 report", f"rows: {len(out)}",
           "neighbourhood file: 140 polygons; AREA_SHORT_CODE is a zero-padded string ('030') -> stored as int (30)",
           "", "openings per former municipality (proposal first pass in brackets; proposal counted licences, so ours are lower):"]
    for m in MUNIS:
        rep.append(f"  {m:12s} {cnt.get(m, 0):6d}  ({expected[m]})  share {cnt.get(m, 0) / len(out):.1%}  (proposal {expected[m] / sum(expected.values()):.1%})")
    rep += [f"former_municipality missing: {out['former_municipality'].isna().sum()}",
            f"is_core = 1: {out['is_core'].mean():.1%}",
            f"nbhd140_id missing: {out['nbhd140_id'].isna().sum()}; distinct neighbourhoods: {out['nbhd140_id'].nunique()}",
            "region_flag:", out["region_flag"].value_counts().to_string(),
            "openings per neighbourhood: min {} / median {:.0f} / max {}".format(
                out["nbhd140_id"].value_counts().min(), out["nbhd140_id"].value_counts().median(),
                out["nbhd140_id"].value_counts().max()),
            "F9 nbhd_id comparison: F9 output not present in DA-FEATURES, not compared."]
    out.to_csv(FEAT / "f7_region.csv", index=False, date_format="%Y-%m-%d")
    write_report("f7_report.txt", rep)
    print("\n".join(rep))


if __name__ == "__main__":
    main()
