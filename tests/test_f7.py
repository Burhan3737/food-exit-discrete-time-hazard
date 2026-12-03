import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

import f7_region as f7
from conftest import FEAT


def test_tidy_muni():
    s = pd.Series(["former Toronto", "North York", "East York", "Oakville", None])
    assert f7.tidy_muni(s).tolist()[:3] == ["Toronto", "North York", "East York"]
    assert f7.tidy_muni(s).isna().tolist()[3:] == [True, True]


def test_compute_flags():
    nb = gpd.GeoDataFrame({"nbhd140_id": [1, 2], "nbhd140_name": ["A", "B"]},
                          geometry=[box(0, 0, 1000, 1000), box(1000, 0, 2000, 1000)], crs="EPSG:2952")
    ap = pd.DataFrame({"ADDRESS_POINT_ID": ["10", "11"], "MUNICIPALITY_NAME": ["former Toronto", "York"],
                       "x_2952": [500.0, 1500.0], "y_2952": [500.0, 500.0]})
    op = pd.DataFrame({
        "licence_no": ["a", "b", "c", "d", "e"],
        "opening_date": pd.to_datetime(["2012-01-01"] * 5),
        "address_point_id": ["10", None, "11", None, None],
        "x_2952": [500.0, 1520.0, 1500.0, np.nan, 900.0],
        "y_2952": [500.0, 500.0, 1050.0, np.nan, 5000.0],   # c: 50 m north of polygons
    })
    out = f7.compute(op, ap, nb).set_index("licence_no")
    assert out.loc["a", "former_municipality"] == "Toronto" and out.loc["a", "is_core"] == 1
    assert out.loc["a", "nbhd140_id"] == 1 and out.loc["a", "region_flag"] == "exact"
    assert out.loc["b", "former_municipality"] == "York" and out.loc["b", "region_flag"] == "nearest_point"
    assert out.loc["c", "nbhd140_id"] == 2 and out.loc["c", "region_flag"] == "nearest_polygon"
    assert out.loc["d", "region_flag"] == "no_coords"
    assert pd.isna(out.loc["d", "former_municipality"]) and pd.isna(out.loc["d", "nbhd140_id"])
    assert pd.isna(out.loc["e", "nbhd140_id"])  # > 100 m from any polygon


@pytest.mark.skipif(not (FEAT / "f7_region.csv").exists(), reason="run f7 first")
def test_output():
    out = pd.read_csv(FEAT / "f7_region.csv")
    assert list(out.columns) == f7.OUT_COLS
    assert set(out["former_municipality"].dropna()) <= set(f7.MUNIS)
    assert out["nbhd140_id"].dropna().between(1, 140).all()
    nc = out["region_flag"] == "no_coords"
    assert out.loc[nc, ["former_municipality", "nbhd140_id"]].isna().all().all()
    # geography is fixed (no timing input), so the as-of rule holds trivially
