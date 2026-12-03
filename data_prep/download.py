"""Download the City of Toronto files needed by F0, F6, F7, F8, F9, F10 and F11.

Usage:
    python data_prep/download.py               # download missing files
    python data_prep/download.py --force       # re-download everything
    python data_prep/download.py --only dinesafe
    python data_prep/download.py --list        # print each dataset's resource list

Resource picks were confirmed with the user on 2026-12-03 and are hard-coded
below so later runs are repeatable. Writes data/manifest.json; the run date is
the SNAPSHOT_DATE used by every later script.

Datasets:
    F0/F6/F7/F8   business licences, Address Points, 140 neighbourhoods, DineSafe (CKAN)
    F9/F10        Neighbourhood Profiles 2006 / 2011 / 2016, 140 model (CKAN neighbourhood-profiles)
    F11           TTC GTFS, current feed (CKAN ttc-routes-and-schedules)
    F11           TTC GTFS archived 2017-07-26 (not on CKAN): the Internet Archive capture of the
                  City's feed, which still has Scarborough RT (Line 3). Fetched by direct URL and
                  checked against a pinned SHA-256; the file content never changes, so fetching it
                  does not move SNAPSHOT_DATE.

A file that is already on disk is never re-downloaded (unless --force). If it is missing from
the manifest it is registered as it is (size, SHA-256, source URL, date), without downloading.

Not downloaded: data/reference/ttc_station_dates.csv (station opening/closing dates for F11) is a
small reference table committed to the repository. It was built on 2026-11-05 from the TTC
"Official Opening Dates" page and the 2017 Spadina-extension page (URLs are in its source_url
columns); edit it by hand if the TTC network changes.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MANIFEST = ROOT / "data" / "manifest.json"
CKAN = "https://ckan0.cf.opendata.inter.prod-toronto.ca/api/3/action/package_show"

# (folder, CKAN slug, exact resource name, local file name)
PICKS = [
    ("business_licences", "municipal-licensing-and-standards-business-licences-and-permits",
     "Business licences data.csv", "business_licences.csv"),
    ("business_licences", "municipal-licensing-and-standards-business-licences-and-permits",
     "business-licence-readme", "business_licences_readme.xls"),
    ("address_points", "address-points-municipal-toronto-one-address-repository",
     "Address Points - 4326.csv", "address_points_4326.csv"),
    ("address_points", "address-points-municipal-toronto-one-address-repository",
     "readme-address-feature-codes", "readme_address_feature_codes.txt"),
    ("neighbourhoods_140", "neighbourhoods",
     "Neighbourhoods - historical 140 - 4326.geojson", "neighbourhoods_140_4326.geojson"),
    ("dinesafe", "dinesafe", "Dinesafe.csv", "dinesafe_current.csv"),
    ("dinesafe/historical", "dinesafe", "Dinesafe Historical Data", "dinesafe_historical.zip"),
    *[("neighbourhood_profiles", "neighbourhood-profiles", f"neighbourhood-profiles-{y}-140-model.csv",
       f"neighbourhood-profiles-{y}-140-model.csv") for y in (2006, 2011, 2016)],
    ("ttc_gtfs", "ttc-routes-and-schedules", "TTC Routes and Schedules Data", "opendata_ttc_schedules.zip"),
]

# Files that are not on CKAN: fetched by direct URL and verified against a pinned SHA-256.
GTFS_2017_URL = ("http://web.archive.org/web/20170726120810id_/"
                 "http://opendata.toronto.ca/TTC/routes/OpenData_TTC_Schedules.zip")
GTFS_2017_SHA256 = "934450575ec10b89bf02f5f6b514b5a151487af505ec39918dab8a7dbb410ffd"
# (folder, URL, local file name, sha256, dataset label, resource name, source timestamp)
ARCHIVED = [
    ("ttc_gtfs_2017", GTFS_2017_URL, "OpenData_TTC_Schedules_20170726.zip", GTFS_2017_SHA256,
     "ttc-routes-and-schedules (Internet Archive capture)", "OpenData_TTC_Schedules.zip",
     "2017-07-26T12:08:10"),
]


def get_resources(slug: str) -> list[dict]:
    for attempt in range(3):
        try:
            r = requests.get(CKAN, params={"id": slug}, timeout=60)
            r.raise_for_status()
            return r.json()["result"]["resources"]
        except Exception as e:  # noqa: BLE001
            if attempt == 2:
                raise
            print(f"  retry package_show {slug}: {e}")
            time.sleep(3 * (attempt + 1))
    return []


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(3):
        try:
            with requests.get(url, stream=True, timeout=300) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            if tmp.stat().st_size == 0:
                raise IOError("empty file")
            tmp.replace(dest)
            return
        except Exception as e:  # noqa: BLE001
            print(f"  attempt {attempt + 1} failed: {e}")
            if tmp.exists():
                tmp.unlink()
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", help="folder name, e.g. dinesafe")
    ap.add_argument("--list", action="store_true", help="print resource lists and exit")
    args = ap.parse_args()

    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {"files": {}}
    today = dt.date.today().isoformat()
    cache: dict[str, list[dict]] = {}
    done, skipped, failed, registered, archived = [], [], [], [], []
    wanted = lambda folder: not args.only or folder == args.only or folder.startswith(args.only + "/")  # noqa: E731

    for folder, slug, res_name, fname in PICKS:
        if not wanted(folder):
            continue
        if slug not in cache:
            cache[slug] = get_resources(slug)
            if args.list:
                print(f"=== {slug}")
                for r in cache[slug]:
                    print(f"  - {r['name']!r} | {r.get('format')} | {r.get('last_modified')}")
        if args.list:
            continue
        dest = RAW / folder / fname
        dest.parent.mkdir(parents=True, exist_ok=True)
        key = f"{folder}/{fname}"
        exists = dest.exists() and dest.stat().st_size > 0
        if exists and not args.force and key in manifest["files"]:
            print(f"skip   {key} (exists)")
            skipped.append(key)
            continue
        match = [r for r in cache[slug] if r["name"] == res_name]
        if len(match) != 1:
            print(f"FAIL   {key}: resource {res_name!r} found {len(match)} times")
            failed.append(key)
            continue
        res = match[0]
        note = None
        if exists and not args.force:
            print(f"reg    {key} (exists, not in manifest: registered without downloading)")
            note = ("registered from the existing local file, not re-downloaded; "
                    "resource_last_modified is the CKAN value on download_date")
            registered.append(key)
        else:
            print(f"get    {key} <- {res['url']}")
            try:
                fetch(res["url"], dest)
            except Exception as e:  # noqa: BLE001
                print(f"FAIL   {key}: {e}")
                failed.append(key)
                continue
            done.append(key)
        manifest["files"][key] = {
            "dataset": slug,
            "resource_name": res_name,
            "source_url": res["url"],
            "resource_last_modified": res.get("last_modified"),
            "local_path": dest.relative_to(ROOT).as_posix(),
            "size_bytes": dest.stat().st_size,
            "sha256": sha256(dest),
            "download_date": today,
        }
        if note:
            manifest["files"][key]["note"] = note

    for folder, url, fname, pinned, dataset, res_name, stamp in ARCHIVED:
        if not wanted(folder):
            continue
        if args.list:
            print(f"=== {dataset} (direct URL, not CKAN)\n  - {url}\n    sha256 {pinned}")
            continue
        dest = RAW / folder / fname
        dest.parent.mkdir(parents=True, exist_ok=True)
        key = f"{folder}/{fname}"
        exists = dest.exists() and dest.stat().st_size > 0
        if not exists or args.force:
            print(f"get    {key} <- {url}")
            new = dest.with_name(dest.name + ".new")
            try:
                fetch(url, new)
            except Exception as e:  # noqa: BLE001
                print(f"FAIL   {key}: {e}")
                failed.append(key)
                continue
            digest = sha256(new)
            if digest != pinned:
                print(f"FAIL   {key}: downloaded SHA-256 {digest} != pinned {pinned}; local file kept as it was")
                new.unlink()
                failed.append(key)
                continue
            new.replace(dest)
        digest = sha256(dest)
        if digest != pinned:
            print(f"FAIL   {key}: local SHA-256 {digest} != pinned {pinned}")
            failed.append(key)
            continue
        if exists and not args.force and key in manifest["files"]:
            print(f"skip   {key} (exists, SHA-256 verified)")
            skipped.append(key)
            continue
        manifest["files"][key] = {
            "dataset": dataset,
            "resource_name": res_name,
            "source_url": url,
            "resource_last_modified": stamp,
            "local_path": dest.relative_to(ROOT).as_posix(),
            "size_bytes": dest.stat().st_size,
            "sha256": digest,
            "download_date": today,
            "note": ("archived copy, content fixed; SHA-256 matches the pinned value"
                     + ("; registered from the existing local file, not re-downloaded"
                        if exists and not args.force else "")),
        }
        (registered if exists and not args.force else archived).append(key)
        print(f"{'reg' if exists and not args.force else 'ok'}    {key} (SHA-256 verified)")

    if args.list:
        return 0
    if done:
        manifest["SNAPSHOT_DATE"] = today
    manifest.setdefault("SNAPSHOT_DATE", today)
    MANIFEST.write_text(json.dumps(manifest, indent=2))
    print(f"\nSummary: downloaded {len(done)}, archived {len(archived)}, registered {len(registered)}, "
          f"skipped {len(skipped)}, failed {len(failed)}")
    for k in failed:
        print(f"  failed: {k}")
    print(f"SNAPSHOT_DATE = {manifest['SNAPSHOT_DATE']}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
