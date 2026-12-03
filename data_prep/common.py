"""Shared helpers for F0, F6, F7, F8: paths, snapshot date, name/address cleaning,
Address Points loading, geocoding, and DineSafe loading.

No teammate common.py / F9 geocoder existed in DA-FEATURES when this was written,
so the rules here follow CLAUDE.md section 7 and F0 step 4.
"""
from __future__ import annotations

import io
import json
import re
import unicodedata
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
FEAT = ROOT / "data" / "features"
SEED = 610
CRS_M = "EPSG:2952"
CRS_LL = "EPSG:4326"

# --- Category settings (D2/D3, confirmed 2026-12-03) ---------------------------
# Fixed-location food categories. Mobile vending (refreshment vehicles, food/ice
# cream trucks, hawkers, sidewalk/curb-lane vending) are separate categories and
# are therefore excluded. SIDEWALK CAFE / CURB LANE CAFE are patio permits held by
# an existing restaurant, not separate food businesses, so they are excluded too.
FOOD_CATEGORIES = {
    "EATING OR DRINKING ESTABLISHMENT": "EATING_DRINKING",
    "EXPANDED EATING/DRINKING ESTABLISHMENT": "EATING_DRINKING",
    "TAKE-OUT OR RETAIL FOOD ESTABLISHMENT": "TAKEOUT_RETAIL",
    # older names mentioned by teammates (absent in the 2026-12-03 file)
    "EATING ESTABLISHMENT": "EATING_DRINKING",
    "RETAIL STORE (FOOD)": "TAKEOUT_RETAIL",
}
MOBILE_CATEGORIES = {
    "MOTORIZED REFRESHMENT VEHICLE OWNER", "NON-MOTORIZED REFRESHMENT VEHICLE OWNER",
    "MOBILE VENDING (ICE CREAM TRUCK)", "MOBILE VENDING (FOOD TRUCK)",
    "HAWKER/PEDLAR ON FOOT", "HAWKER/PEDLAR WITH MOTOR VEHICLE", "HAWKER/PEDLAR WITH PUSH CART",
    "SIDEWALK VENDING", "CURBLANE VENDING",
}


def snapshot_date() -> pd.Timestamp:
    m = json.loads((ROOT / "data" / "manifest.json").read_text())
    return pd.Timestamp(m["SNAPSHOT_DATE"])


# --- Text cleaning -------------------------------------------------------------
LEGAL = {"INC", "INCORPORATED", "LTD", "LIMITED", "CORP", "CORPORATION", "CO", "COMPANY"}


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def clean_name(s) -> str:
    """'Café Roma Inc.' -> 'CAFE ROMA'."""
    if not isinstance(s, str):
        return ""
    s = strip_accents(s.upper()).replace("&", " AND ")
    s = re.sub(r"[^A-Z0-9 ]", " ", s)
    toks = [t for t in s.split() if t not in LEGAL]
    return " ".join(toks)


# Street types -> Address Points style (checked against LINEAR_NAME_TYPE values).
SUFFIX = {
    "STREET": "ST", "AVENUE": "AVE", "AV": "AVE", "ROAD": "RD", "DRIVE": "DR",
    "BOULEVARD": "BLVD", "BLV": "BLVD", "CRESCENT": "CRES", "CRESC": "CRES", "COURT": "CRT", "CT": "CRT",
    "PLACE": "PL", "CIRCLE": "CRCL", "CIR": "CRCL", "TRAIL": "TRL", "SQUARE": "SQ",
    "TERRACE": "TER", "TERR": "TER", "GARDENS": "GDNS", "GDN": "GDNS", "GROVE": "GRV",
    "PARKWAY": "PKWY", "PKY": "PKWY", "HEIGHTS": "HTS", "CIRCUIT": "CRCT", "CIRCT": "CRCT",
    "GATE": "GT", "PATHWAY": "PTWY", "PTWAY": "PTWY", "LN": "LANE", "PARK": "PK",
}
DIRS = {"WEST": "W", "EAST": "E", "NORTH": "N", "SOUTH": "S"}
_POSTAL = re.compile(r"\s+[A-Z]\d[A-Z]\s?\d[A-Z]\d\s*$")


def clean_address(s) -> str:
    """'123 Queen St. W., #5' / '123 QUEEN STREET WEST' / '123 Queen St W Unit 2' -> '123 QUEEN ST W'."""
    if not isinstance(s, str):
        return ""
    s = strip_accents(s.upper().strip())
    s = _POSTAL.sub("", s)                      # DineSafe current: '... None M4A 1X1'
    s = re.sub(r"\s+NONE$", "", s)
    s = s.split(",")[0]                         # unit part after a comma ('#304', 'T59', 'Unit-0')
    s = re.sub(r"\b(UNIT|SUITE|STE|APT)\b\.?\s*[-#]?\s*\S+", " ", s)
    s = re.sub(r"#\s*\S+", " ", s)
    s = re.sub(r"[.,']", "", s)
    toks = s.split()
    if not toks:
        return ""
    # direction only in last position (so 'THE WEST MALL' is untouched)
    if len(toks) >= 3 and toks[-1] in DIRS:
        toks[-1] = DIRS[toks[-1]]
    # street type: last token, or the one before a trailing direction
    i = len(toks) - 2 if (len(toks) >= 3 and toks[-1] in DIRS.values()) else len(toks) - 1
    if i >= 2 and toks[i] in SUFFIX:  # need number + name before it
        toks[i] = SUFFIX[toks[i]]
    return " ".join(toks)


def split_number(addr: str) -> tuple[str, str]:
    """'325B QUEEN ST W' -> ('325B', 'QUEEN ST W')."""
    p = addr.split(" ", 1)
    return (p[0], p[1]) if len(p) == 2 else (addr, "")


def fix_number(addr: str) -> str | None:
    """Fallback 1: '325B X' -> '325 X', '1060-62 X' -> '1060 X', '650 1/2 X' -> '650 X'."""
    num, street = split_number(addr)
    if street.startswith("1/2 "):
        street = street[4:]
        return f"{num} {street}" if num.isdigit() else None
    m = re.match(r"^(\d+)(?:[A-Z]+|-\d+[A-Z]?|\s*1/2)$", num)
    if m and street:
        return f"{m.group(1)} {street}"
    return None


# --- Address Points + geocoder -------------------------------------------------
def load_address_points() -> pd.DataFrame:
    """Address Points with cleaned key, lat/lon, x/y (EPSG:2952), building root (D5)."""
    from pyproj import Transformer

    cols = ["ADDRESS_POINT_ID", "ADDRESS_POINT_ID_LINK", "ADDRESS_FULL", "LO_NUM", "LO_NUM_SUF",
            "HI_NUM", "LINEAR_NAME_FULL", "MUNICIPALITY_NAME", "WARD", "MAINT_STAGE", "geometry"]
    ap = pd.read_csv(RAW / "address_points" / "address_points_4326.csv", dtype=str, usecols=cols)
    xy = ap["geometry"].str.extract(r"\[\[\s*(-?[\d.]+),\s*(-?[\d.]+)")
    ap["lon"] = xy[0].astype(float)
    ap["lat"] = xy[1].astype(float)
    t = Transformer.from_crs(CRS_LL, CRS_M, always_xy=True)
    ap["x_2952"], ap["y_2952"] = t.transform(ap["lon"].values, ap["lat"].values)
    ap["ward"] = pd.to_numeric(ap["WARD"], errors="coerce")
    ap["addr_key"] = ap["ADDRESS_FULL"].map(clean_address)
    # D5: group addresses of one property (mall with several street numbers) via
    # ADDRESS_POINT_ID_LINK -> parent point; follow chains to the root.
    link = dict(zip(ap["ADDRESS_POINT_ID"], ap["ADDRESS_POINT_ID_LINK"]))

    def root(p):
        for _ in range(10):
            q = link.get(p)
            if not isinstance(q, str):
                return p
            p = q
        return p

    ap["building_root"] = ap["ADDRESS_POINT_ID"].map(root)
    ap["is_root"] = ap["ADDRESS_POINT_ID"] == ap["building_root"]
    ap["lo_num"] = pd.to_numeric(ap["LO_NUM"], errors="coerce")
    ap["street_key"] = ap["addr_key"].map(lambda a: split_number(a)[1])
    return ap.drop(columns=["geometry", "WARD"])


class Geocoder:
    """F0 step 4: exact -> ward tie-break -> number fix -> nearest number (+-20, same parity)
    -> DineSafe coordinates (optional)."""

    def __init__(self, ap: pd.DataFrame, dinesafe_xy: pd.DataFrame | None = None, max_num_gap: int = 20):
        # prefer root (main) points, then REGULAR over RESERVED, then lowest id
        ap = ap.assign(_r=(~ap["is_root"]).astype(int), _m=(ap["MAINT_STAGE"] != "REGULAR").astype(int),
                       _id=pd.to_numeric(ap["ADDRESS_POINT_ID"]))
        self.ap = ap.sort_values(["addr_key", "_r", "_m", "_id"])
        self.by_key = {k: g for k, g in self.ap.groupby("addr_key", sort=False)}
        plain = self.ap[self.ap["LO_NUM_SUF"].isna() & self.ap["HI_NUM"].isna() & self.ap["lo_num"].notna()]
        self.by_street = {k: g[["lo_num", "addr_key"]].drop_duplicates("lo_num")
                          for k, g in plain.groupby("street_key", sort=False)}
        self.max_gap = max_num_gap
        self.ds = None
        if dinesafe_xy is not None and len(dinesafe_xy):
            self.ds = dinesafe_xy.set_index("addr_key")

    def _pick(self, g: pd.DataFrame, ward) -> tuple[pd.Series, bool]:
        if g["ward"].nunique() <= 1:
            return g.iloc[0], False
        if pd.notna(ward):
            w = g[g["ward"] == ward]
            if len(w):
                return w.iloc[0], True
        return g.iloc[0], True

    def geocode_one(self, addr: str, ward=None) -> dict:
        out = {"geocode_method": "unmatched", "address_point_id": None, "building_root": None,
               "lat": np.nan, "lon": np.nan, "x_2952": np.nan, "y_2952": np.nan,
               "ap_municipality": None, "ap_ward": np.nan}

        def fill(row, method):
            out.update(geocode_method=method, address_point_id=row["ADDRESS_POINT_ID"],
                       building_root=row["building_root"], lat=row["lat"], lon=row["lon"],
                       x_2952=row["x_2952"], y_2952=row["y_2952"],
                       ap_municipality=row["MUNICIPALITY_NAME"], ap_ward=row["ward"])
            return out

        if not addr:
            return out
        g = self.by_key.get(addr)
        if g is not None:
            row, tie = self._pick(g, ward)
            return fill(row, "ward_tiebreak" if tie else "exact")
        fixed = fix_number(addr)
        if fixed and fixed in self.by_key:
            row, _ = self._pick(self.by_key[fixed], ward)
            return fill(row, "number_fix")
        num, street = split_number(fixed or addr)
        if num.isdigit() and street in self.by_street:
            n = int(num)
            s = self.by_street[street]
            s = s[(s["lo_num"] % 2 == n % 2) & ((s["lo_num"] - n).abs() <= self.max_gap)]
            if len(s):
                order = ((s["lo_num"] - n).abs() * 2 + (s["lo_num"] > n)).argsort()
                for k in s.iloc[order.values]["addr_key"]:
                    g = self.by_key[k]
                    # Street names repeat across former municipalities ('ELM ST' downtown and in
                    # York): when the licence ward is known, the neighbour number must be in it.
                    if pd.notna(ward) and not (g["ward"] == ward).any():
                        continue
                    row, _ = self._pick(g, ward)
                    return fill(row, "nearest_number")
        if self.ds is not None and addr in self.ds.index:
            r = self.ds.loc[addr]
            out.update(geocode_method="dinesafe", lat=r["lat"], lon=r["lon"],
                       x_2952=r["x_2952"], y_2952=r["y_2952"])
        return out

    def geocode(self, addrs: pd.Series, wards: pd.Series | None = None) -> pd.DataFrame:
        """Geocode unique (address, ward) pairs, return a frame aligned to addrs."""
        wards = wards if wards is not None else pd.Series(np.nan, index=addrs.index)
        pairs = pd.DataFrame({"a": addrs.values, "w": wards.values}).drop_duplicates()
        res = [self.geocode_one(a, w) for a, w in zip(pairs["a"], pairs["w"])]
        pairs = pd.concat([pairs.reset_index(drop=True), pd.DataFrame(res)], axis=1)
        left = pd.DataFrame({"a": addrs.values, "w": wards.values})
        out = left.merge(pairs, on=["a", "w"], how="left").drop(columns=["a", "w"])
        out.index = addrs.index
        out["matched_exact"] = out["geocode_method"].isin(["exact", "ward_tiebreak"]).astype(int)
        return out


def building_key(geo: pd.DataFrame, address_clean: pd.Series) -> pd.Series:
    """'AP' + root ADDRESS_POINT_ID (D5: one key per mall/property), else 'TXT:' + address."""
    return np.where(geo["building_root"].notna(), "AP" + geo["building_root"].astype(str),
                    "TXT:" + address_clean)


# --- DineSafe ------------------------------------------------------------------
def _read_hist_csv(raw: bytes) -> pd.DataFrame:
    t = raw.decode("utf-8", errors="replace")
    if t.startswith('""'):          # 2020-2022: stray quote before header ...
        t = t[1:]
    t = t.rstrip()
    if t.endswith('"""'):            # ... and after the last field
        t = t[:-1]
    return pd.read_csv(io.StringIO(t), dtype=str)


def load_dinesafe(log: list | None = None) -> pd.DataFrame:
    """Stack historical 2001-2023 + current into one row per inspection:
    establishment_id, inspection_id, name, address, inspection_date, lat, lon, source."""
    frames = []
    z = zipfile.ZipFile(RAW / "dinesafe" / "historical" / "dinesafe_historical.zip")
    for n in sorted(x for x in z.namelist() if x.endswith(".csv")):
        d = _read_hist_csv(z.read(n))
        f = pd.DataFrame({
            "establishment_id": d["Establishment ID"].str.strip(),
            "inspection_id": d["Inspection ID"].str.strip(),
            "name": d["Establishment Name"],
            "address": d["Establishment Address"],
            "inspection_date": pd.to_datetime(d["Inspection Date"], format="mixed", errors="coerce"),
            "lat": pd.to_numeric(d["Latitude"], errors="coerce"),
            "lon": pd.to_numeric(d["Longitude"], errors="coerce"),
            "source": Path(n).name,
        })
        if log is not None:
            log.append(f"{Path(n).name}: {len(d)} rows, {f['inspection_id'].nunique()} inspections, "
                       f"bad dates {f['inspection_date'].isna().sum()}")
        frames.append(f)
    c = pd.read_csv(RAW / "dinesafe" / "dinesafe_current.csv", dtype=str)
    # current file has no inspection id; oldEstId continues the historical Establishment ID
    est = c["oldEstId"].where(c["oldEstId"].notna() & (c["oldEstId"].str.strip() != ""), c["estId"])
    f = pd.DataFrame({
        "establishment_id": est.str.strip(), "inspection_id": pd.NA, "name": c["estName"],
        "address": c["address"], "inspection_date": pd.to_datetime(c["inspectionDate"], errors="coerce"),
        "lat": pd.to_numeric(c["latitude"], errors="coerce"),
        "lon": pd.to_numeric(c["longitude"], errors="coerce"), "source": "dinesafe_current.csv",
    })
    if log is not None:
        log.append(f"dinesafe_current.csv: {len(c)} rows")
    frames.append(f)
    ds = pd.concat(frames, ignore_index=True)
    ds = ds[ds["inspection_date"].notna()]
    has_id = ds["inspection_id"].notna()
    a = ds[has_id].drop_duplicates("inspection_id")
    b = ds[~has_id]
    ds = pd.concat([a, b], ignore_index=True)
    # historical 2023 and current overlap (Nov-Dec 2023): drop same establishment+date
    ds = ds.drop_duplicates(["establishment_id", "inspection_date"]).reset_index(drop=True)
    if log is not None:
        log.append(f"stacked, one row per inspection: {len(ds)}")
    return ds


def dinesafe_address_xy(ds: pd.DataFrame) -> pd.DataFrame:
    """Median DineSafe coordinates per cleaned address (F0 fallback 3)."""
    from pyproj import Transformer

    d = ds[ds["lat"].between(43.5, 43.9) & ds["lon"].between(-79.7, -79.0)].copy()
    d["addr_key"] = d["address"].map(clean_address)
    d = d[d["addr_key"] != ""].groupby("addr_key")[["lat", "lon"]].median().reset_index()
    t = Transformer.from_crs(CRS_LL, CRS_M, always_xy=True)
    d["x_2952"], d["y_2952"] = t.transform(d["lon"].values, d["lat"].values)
    return d


def write_report(name: str, lines: list[str]) -> None:
    FEAT.mkdir(parents=True, exist_ok=True)
    (FEAT / name).write_text("\n".join(str(x) for x in lines) + "\n")
