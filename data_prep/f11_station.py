"""F11 distance to the nearest subway/RT station carrying passengers on the opening date.

Ported from docs/provenance/F9_F10_F11_features.ipynb (section 7, 8). Only the inputs changed:
rows, dates and coordinates come from F0 (x_2952 / y_2952), former municipality from F7.
Station logic is unchanged:
  * station = all stops of a GTFS route_type 1 route grouped by name, point = mean of platforms;
  * positions from the archived 2017-07-26 City feed (Lines 1-4 incl. Scarborough RT, SHA-256
    pinned in download.py) plus the 6 Spadina-extension stations from the current feed;
  * open dates from data/reference/ttc_station_dates.csv: extension from public service
    2017-12-17, Line 3 only stations until 2023-07-24;
  * as-of rule: a station counts only if open_from <= opening_date < open_until.
Feeds are read straight from the zip files.

Output: data/features/f11_station.csv (+ f11_report.txt)
"""
from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CRS_LL, CRS_M, FEAT, RAW, ROOT, write_report  # noqa: E402
from download import GTFS_2017_SHA256  # noqa: E402

GTFS_2017 = RAW / "ttc_gtfs_2017" / "OpenData_TTC_Schedules_20170726.zip"
GTFS_NOW = RAW / "ttc_gtfs" / "opendata_ttc_schedules.zip"
STATION_DATES = ROOT / "data" / "reference" / "ttc_station_dates.csv"
OLD_OUTPUT = (ROOT.parent / "projectImplementation" / "01_feature_extraction_F9_F10_F11"
              / "output" / "features_F9_F10_F11.csv")
# track positions in the 2017 feed, not stations
NOT_STATIONS = {"DAVIS BUILD-UP", "KENNEDY ARRIVE", "MCCOWAN ARRIVE", "LAWRENCE WEST CENTRE POCKET",
                "YORK MILLS POCKET"}
NEAR_M = 500
OUT_COLS = ["licence_no", "opening_date", "dist_station_m", "log_dist_station", "station_within_500m",
            "nearest_station"]


# --- Stations ------------------------------------------------------------------------------
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_gtfs(feed: Path, name: str, **kw) -> pd.DataFrame:
    """One GTFS table from a zip file (or an unzipped folder)."""
    if feed.is_dir():
        return pd.read_csv(feed / name, **kw)
    with zipfile.ZipFile(feed) as z, z.open(name) as f:
        return pd.read_csv(f, **kw)


def rail_stations(feed: Path) -> pd.DataFrame:
    """One row per subway/RT station: station, lat, lon (mean of platforms), lines."""
    routes = read_gtfs(feed, "routes.txt")
    rail = routes[routes["route_type"] == 1]
    trips = read_gtfs(feed, "trips.txt", usecols=["route_id", "trip_id"])
    trips = trips[trips["route_id"].isin(rail["route_id"])]
    st = read_gtfs(feed, "stop_times.txt", usecols=["trip_id", "stop_id"])
    st = st[st["trip_id"].isin(trips["trip_id"])].merge(trips, on="trip_id")[["stop_id", "route_id"]].drop_duplicates()
    stops = read_gtfs(feed, "stops.txt").merge(st, on="stop_id").merge(
        rail[["route_id", "route_short_name"]], on="route_id")
    stops["station"] = (stops["stop_name"].str.upper()
                        .str.replace(r"\s*-\s*.*PLATFORM.*$", "", regex=True).str.strip())
    return (stops[~stops["station"].isin(NOT_STATIONS)]
            .groupby("station").agg(lat=("stop_lat", "mean"), lon=("stop_lon", "mean"),
                                    lines=("route_short_name", lambda s: ",".join(sorted(set(map(str, s))))))
            .reset_index())


def to_xy(lon, lat) -> tuple[np.ndarray, np.ndarray]:
    t = Transformer.from_crs(CRS_LL, CRS_M, always_xy=True)
    return t.transform(np.asarray(lon, dtype=float), np.asarray(lat, dtype=float))


def build_stations(rep: list[str] | None = None, check_sha: bool = True) -> pd.DataFrame:
    """Stations with open_from / open_until and EPSG:2952 x_m / y_m."""
    if check_sha:
        assert sha256(GTFS_2017) == GTFS_2017_SHA256, "archived 2017 feed changed (SHA-256 mismatch)"
    s2017 = rail_stations(GTFS_2017)
    s_now = rail_stations(GTFS_NOW)

    dates = pd.read_csv(STATION_DATES)
    tysse = dates[dates["segment"].str.startswith("Toronto-York Spadina")].iloc[0]
    srt = dates[dates["line"] == "Line 3"].iloc[0]
    tysse_from = pd.Timestamp(tysse["public_service_date"])
    srt_until = pd.Timestamp(srt["closing_date_last_service"])
    last_change = pd.Timestamp(dates.loc[dates["public_service_date"] < "2017-01-01", "public_service_date"].max())

    tysse_names = [n.upper() for n in tysse["stations_named_on_source"].split("; ")]
    new = s_now[s_now["station"].str.replace(" STATION", "").isin(tysse_names)].copy()
    assert len(new) == 6, new

    s2017["open_from"] = last_change
    s2017["open_until"] = np.where(s2017["lines"] == "3", srt_until, pd.NaT)
    new["open_from"], new["open_until"] = tysse_from, pd.NaT
    stations = pd.concat([s2017, new], ignore_index=True)
    stations["open_from"] = pd.to_datetime(stations["open_from"])
    stations["open_until"] = pd.to_datetime(stations["open_until"])
    stations["x_m"], stations["y_m"] = to_xy(stations["lon"], stations["lat"])

    if rep is not None:
        both = s2017.merge(s_now, on="station", suffixes=("_17", "_now"))
        x1, y1 = to_xy(both["lon_17"], both["lat_17"])
        x2, y2 = to_xy(both["lon_now"], both["lat_now"])
        sh = np.hypot(x1 - x2, y1 - y2)
        rep += [f"stations: {len(s2017)} in the 2017-07-26 feed (SHA-256 verified), {len(s_now)} in the current feed",
                f"  in both feeds: {len(both)}; position shift median {np.median(sh):.0f} m, max {sh.max():.0f} m",
                f"  every 2017-feed station open by {last_change.date()} (last change before 2017)",
                f"  Line 3 only, open until {srt_until.date()}: {stations.loc[stations['open_until'].notna(), 'station'].tolist()}",
                f"  Spadina extension, open from {tysse_from.date()}: {new['station'].tolist()}",
                f"  station table: {len(stations)} rows"]
    return stations


# --- Pure logic (unit-tested) --------------------------------------------------------------
def station_open(stations: pd.DataFrame, days) -> np.ndarray:
    """Boolean matrix [len(days), len(stations)]: open_from <= day < open_until (NaT = still open)."""
    day = pd.to_datetime(pd.Series(days)).to_numpy()[:, None]
    until = stations["open_until"]
    return ((stations["open_from"].to_numpy()[None, :] <= day)
            & (until.isna().to_numpy()[None, :] | (day < until.to_numpy()[None, :])))


def nearest_open_station(x, y, days, stations: pd.DataFrame) -> pd.DataFrame:
    """Distance (m) and name of the nearest station open on each day."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    d = np.hypot(x[:, None] - stations["x_m"].to_numpy()[None, :],
                 y[:, None] - stations["y_m"].to_numpy()[None, :])
    d[~station_open(stations, days)] = np.inf
    k = d.argmin(axis=1)
    dist = d[np.arange(len(x)), k]
    assert np.isfinite(dist).all(), "a row has no open station"
    return pd.DataFrame({"dist_station_m": dist, "nearest_station": stations["station"].to_numpy()[k]})


def compute(op: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    out = op[["licence_no", "opening_date"]].copy().reset_index(drop=True)
    xy = op[["x_2952", "y_2952"]].reset_index(drop=True)
    has = xy["x_2952"].notna() & xy["y_2952"].notna()
    out["dist_station_m"] = np.nan
    out["nearest_station"] = pd.Series(pd.NA, index=out.index, dtype="object")
    if has.any():
        r = nearest_open_station(xy.loc[has, "x_2952"], xy.loc[has, "y_2952"], out.loc[has, "opening_date"], stations)
        out.loc[has, "dist_station_m"] = r["dist_station_m"].to_numpy()
        out.loc[has, "nearest_station"] = r["nearest_station"].to_numpy()
    out["log_dist_station"] = np.log(out["dist_station_m"])
    out["station_within_500m"] = (out["dist_station_m"] <= NEAR_M).astype("Int64").where(has)
    return out[OUT_COLS]


def check_leakage(out: pd.DataFrame, stations: pd.DataFrame) -> None:
    st = out.dropna(subset=["nearest_station"]).merge(
        stations[["station", "open_from", "open_until"]], left_on="nearest_station", right_on="station")
    assert len(st) == out["nearest_station"].notna().sum()
    assert (st["open_from"] <= st["opening_date"]).all(), "station not yet open"
    assert (st["open_until"].isna() | (st["opening_date"] < st["open_until"])).all(), "station already closed"


def compare_old(out: pd.DataFrame, op: pd.DataFrame, rep: list[str]) -> None:
    rep += ["", "COMPARISON WITH THE NOTEBOOK OUTPUT (features_F9_F10_F11.csv, provisional geocode)"]
    if not OLD_OUTPUT.exists():
        rep.append(f"  old output not found at {OLD_OUTPUT}; not compared")
        return
    old = pd.read_csv(OLD_OUTPUT, dtype={"licence_no": str},
                      usecols=["licence_no", "x_m", "y_m", "dist_station_m", "nearest_station", "station_within_500m"])
    m = out.merge(op[["licence_no", "x_2952", "y_2952"]], on="licence_no").merge(
        old, on="licence_no", how="left", suffixes=("", "_old"), indicator=True)
    found = m["_merge"] == "both"
    rep.append(f"  openings: {len(out):,}; licence_no found in old file: {found.sum():,} ({found.mean():.2%})")
    m = m[found]
    b = m["dist_station_m"].notna() & m["dist_station_m_old"].notna()
    rep.append(f"  distance present: new {m['dist_station_m'].notna().sum():,}, old {m['dist_station_m_old'].notna().sum():,}, "
               f"both {b.sum():,}")
    d = (m["dist_station_m"] - m["dist_station_m_old"]).abs()[b]
    rep.append(f"  |dist_station_m diff| m: median {d.median():.1f}, p90 {d.quantile(0.9):.1f}, p99 {d.quantile(0.99):.1f}, "
               f"max {d.max():.1f}; identical (<0.01 m) {(d < 0.01).mean():.2%}; > 50 m {(d > 50).sum()}")
    rep.append(f"  same nearest_station: {(m.loc[b, 'nearest_station'] == m.loc[b, 'nearest_station_old']).mean():.2%}; "
               f"same station_within_500m: {(m.loc[b, 'station_within_500m'] == m.loc[b, 'station_within_500m_old']).mean():.2%}")
    shift = np.hypot(m["x_2952"] - m["x_m"], m["y_2952"] - m["y_m"])[b]
    rep.append(f"  point shift F0 vs notebook geocode: median {shift.median():.1f} m, p90 {shift.quantile(0.9):.1f} m, "
               f"max {shift.max():.0f} m; identical (<0.01 m) {(shift < 0.01).mean():.2%}")
    moved = shift[shift >= 0.01]
    rep.append(f"  among the {len(moved):,} moved points: shift median {moved.median():.1f} m, "
               f"p90 {moved.quantile(0.9):.1f} m, > 100 m: {(moved > 100).sum()}")
    rep.append(f"  |dist diff| <= point shift (triangle inequality, i.e. explained by the move): "
               f"{(d <= shift + 1e-6).mean():.2%}")
    big = m[b & (d > 1000)]
    if len(big):
        f0 = pd.read_csv(FEAT / "f0_openings.csv", dtype={"licence_no": str},
                         usecols=["licence_no", "address_clean", "ward", "geocode_method"]).set_index("licence_no")
        rep.append(f"  rows with |dist diff| > 1 km: {len(big)}")
        for r in big.itertuples():
            g = f0.loc[r.licence_no]
            rep.append(f"    {r.licence_no} {g['address_clean']} (licence ward {g['ward']:.0f}, F0 {g['geocode_method']}): "
                       f"point moved {shift[r.Index]:,.0f} m, {r.dist_station_m_old:,.0f} -> {r.dist_station_m:,.0f} m")
    rep += ["  Causes of differences:",
            "    1. Station table, distance formula and as-of rule are identical: where the point is identical "
            "the distance is identical, and every difference is within the point shift (triangle inequality).",
            "    2. Small shifts (metres): F0 takes one Address Point per address (root/main point, REGULAR, lowest "
            "id); the notebook averaged all points of an address within the ward.",
            "    3. Coverage: F0 places openings the notebook left unmatched (DineSafe fallback, number fixes), and "
            "leaves a few unmatched that the notebook placed (address ranges such as '298A-300 SPADINA AVE')."]
    if len(big) and (big["licence_no"].map(f0["address_clean"]) == "4 ELM ST").any():
        rep.append("    4. Large shifts: F0's nearest-number fallback ignores the licence ward, so '4 ELM ST' (ward 11, "
                   "downtown) was matched to '2 Elm St' in York (ward 5), about 11.9 km away. This is an F0 issue, "
                   "not an F11 one; the notebook's ward-aware lookup placed it downtown.")


def main() -> None:
    op = pd.read_csv(FEAT / "f0_openings.csv", dtype={"licence_no": str}, parse_dates=["opening_date"],
                     usecols=["licence_no", "opening_date", "x_2952", "y_2952"])
    f7 = pd.read_csv(FEAT / "f7_region.csv", dtype={"licence_no": str}, parse_dates=["opening_date"],
                     usecols=["licence_no", "opening_date", "former_municipality"])
    assert not op.duplicated(["licence_no", "opening_date"]).any()

    rep = ["F11 report (distance to the nearest subway/RT station open on the opening date)",
           "inputs: F0 openings (rows, dates, x_2952/y_2952), F7 former_municipality (checks only), "
           "TTC GTFS 2017-07-26 archive + current feed (zip), data/reference/ttc_station_dates.csv", ""]
    stations = build_stations(rep)
    assert (stations.loc[stations["open_from"] < "2017-01-01", "open_from"] < op["opening_date"].min()).all(), \
        "a 2017-feed station opened inside the study window"

    out = compute(op, stations)
    check_leakage(out, stations)
    has = out["dist_station_m"].notna()
    assert has.sum() == op["x_2952"].notna().sum()

    rep += ["", f"OUTPUT rows: {len(out):,} (F0 openings: {len(op):,}); without coordinates: {(~has).sum()} -> NaN/blank",
            "LEAKAGE CHECK passed: every nearest station was open on the opening date "
            "(open_from <= opening_date < open_until)",
            f"dist_station_m: median {out['dist_station_m'].median():,.0f} m, mean {out['dist_station_m'].mean():,.0f}, "
            f"min {out['dist_station_m'].min():.0f}, max {out['dist_station_m'].max():,.0f}",
            f"station_within_500m share: {out['station_within_500m'].astype(float).mean():.1%}",
            "", "CHECK median distance by former municipality (F7):"]
    j = out.merge(f7, on=["licence_no", "opening_date"], how="left")
    med = j.groupby("former_municipality")["dist_station_m"].agg(["median", "count"]).sort_values("median")
    rep += [f"  {k:12s} {r['median']:7,.0f} m  (n={int(r['count'])})" for k, r in med.iterrows()]

    yu = stations.loc[stations["station"].str.startswith("YORK UNIVERSITY")].iloc[0]
    tysse_from = stations.loc[stations["open_from"] > "2017-01-01", "open_from"].min()
    near = np.hypot(op["x_2952"] - yu["x_m"], op["y_2952"] - yu["y_m"]) <= 1000
    rep.append(f"CHECK openings within 1 km of York University station, distance to nearest OPEN station:")
    for after, g in out[near].groupby(out.loc[near, "opening_date"] >= tysse_from):
        lab = f"from {tysse_from.date()}" if after else f"before {tysse_from.date()}"
        dd = g["dist_station_m"]
        rep.append(f"  {lab:18s} n={len(g):3d}  min {dd.min():,.0f}  median {dd.median():,.0f}  max {dd.max():,.0f} m")
    srt = stations.loc[stations["open_until"].notna(), "station"]
    after = out["opening_date"] >= stations["open_until"].dropna().min()
    rep.append(f"openings on/after the Line 3 closure: {after.sum()} (window ends "
               f"{op['opening_date'].max().date()}); openings whose nearest station is Line 3 only: "
               f"{out['nearest_station'].isin(srt).sum()}")
    rep.append("most frequent nearest stations: " + ", ".join(
        f"{k} {v}" for k, v in out["nearest_station"].value_counts().head(5).items()))

    f9 = FEAT / "f9_f10_census.csv"
    if f9.exists():
        c = pd.read_csv(f9, dtype={"licence_no": str}, parse_dates=["opening_date"]).merge(
            out, on=["licence_no", "opening_date"])
        sp = c[["pop_density", "income_pctile", "renter_share", "log_dist_station"]].astype(float).rank().corr().round(2)
        rep += ["Spearman correlations with F9/F10:"] + ["  " + ln for ln in sp.to_string().splitlines()]

    compare_old(out, op, rep)

    out.to_csv(FEAT / "f11_station.csv", index=False, date_format="%Y-%m-%d")
    write_report("f11_report.txt", rep)
    print("\n".join(rep))


if __name__ == "__main__":
    main()
