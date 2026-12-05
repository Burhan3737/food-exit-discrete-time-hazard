"""Final dataset: join every feature file onto F0, add E1/E2/E3 labels and censoring, and expand
eligible openings into person-period (licence-year) tables for the discrete-time hazard model.

Outputs (data/final/)
  openings.csv               all openings, all features + labels + has_coords / model_eligible
  person_period_e2.csv       main definition (E2)
  person_period_e1.csv       sensitivity: any cancellation of the first licence
  person_period_e3.csv       sensitivity: address goes dark
  dataset_report.txt
and docs/data_dictionary.md (generated from feature_sets.COLUMN_DOCS).

Usage
  python data_prep/build_dataset.py                    # every feature file must exist
  python data_prep/build_dataset.py --allow-missing    # development: skip missing feature files
  python data_prep/build_dataset.py --max-k 3          # cap licence-years at 3

Censoring (frozen project rule): split censor date C; licence-year k is observed only if
((C - 180 d - opening).days / 365.25) - 0.5 >= k, i.e. its renewal recording deadline
(opening + k y + 6 months) plus the 180-day look-ahead is on or before C.
"""
from __future__ import annotations

import argparse
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import feature_sets as fs  # noqa: E402
from common import FEAT, ROOT, snapshot_date  # noqa: E402
from f0_openings import STILL_OPEN_DAYS, exit_year  # noqa: E402

# ---- Frozen parameters ---------------------------------------------------------------
CENSOR_DATES = {"train": "2016-01-01", "validate": "2017-12-31", "test": "2019-12-31"}
LOOKAHEAD_DAYS = STILL_OPEN_DAYS          # 180: same still-open rule as E2
MODEL_SPLITS = tuple(CENSOR_DATES)
# Production cohort (decision A11): 2022-23 openings, evaluation only. Its censor date is the data
# snapshot (same 180-day look-ahead), so its labels use everything known today. It gets person-period
# rows so the frozen model can be scored on it; it is never used for training or for any choice.
PRODUCTION = "production"
EVAL_SPLITS = MODEL_SPLITS + (PRODUCTION,)
DEFINITIONS = ("e2", "e1", "e3")          # E2 main, E1/E3 sensitivity

FINAL = ROOT / "data" / "final"
DICTIONARY = ROOT / "docs" / "data_dictionary.md"

KEY = fs.KEY
ID_COLS = ["licence_no", "opening_date", "business_id", "split"]
LABEL_COLS = ["e1_exit", "e1_exit_date", "e1_exit_year", "e3_exit", "e3_exit_date", "e3_exit_year",
              "e3_censor_year", "label_censor_date", "k_observed"]
FLAG_COLS = ["has_coords", "model_eligible"]
DATE_COLS = ["last_cancel_date", "exit_date", "e1_exit_date", "e3_exit_date", "label_censor_date"]

# definition -> (event flag, event year, censor-at year or None)
LABELS = {"e2": ("e2_exit", "exit_year", None),
          "e1": ("e1_exit", "e1_exit_year", None),
          "e3": ("e3_exit", "e3_exit_year", "e3_censor_year")}

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


# ---- Reading and joining -------------------------------------------------------------
def read_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"licence_no": str, "opening_date": str, "business_id": str,
                                    "address_point_id": str})


def check_keys(df: pd.DataFrame, name: str) -> None:
    for c in KEY:
        if c not in df.columns:
            raise ValueError(f"{name}: key column {c!r} missing")
        if df[c].isna().any():
            raise ValueError(f"{name}: {int(df[c].isna().sum())} blank values in key column {c!r}")
    bad = ~df["opening_date"].str.match(_DATE_RE)
    if bad.any():
        raise ValueError(f"{name}: opening_date must be YYYY-MM-DD, e.g. {df.loc[bad, 'opening_date'].iloc[0]!r}")


def select_contract(df: pd.DataFrame, name: str, cols: list[str], log: list[str]) -> pd.DataFrame:
    """Keep the key + contract columns. Missing contract columns are an error; extra columns
    are dropped (this also keeps any name-like column out of the final tables)."""
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: contract columns missing: {missing}")
    extra = [c for c in df.columns if c not in KEY + cols]
    if extra:
        log.append(f"  {name}: extra columns dropped: {extra}")
    return df[KEY + cols]


def join_features(f0: pd.DataFrame, parts: list[tuple[str, pd.DataFrame]], strict: bool = True,
                  log: list[str] | None = None) -> pd.DataFrame:
    """Left-join each feature frame onto F0 on (licence_no, opening_date), one-to-one."""
    log = log if log is not None else []
    check_keys(f0, "f0")
    if f0.duplicated(KEY).any():
        raise ValueError(f"f0: {int(f0.duplicated(KEY).sum())} duplicate keys")
    out = f0.copy()
    f0_keys = pd.MultiIndex.from_frame(f0[KEY])
    for name, p in parts:
        check_keys(p, name)
        clash = [c for c in p.columns if c not in KEY and c in out.columns]
        if clash:
            raise ValueError(f"{name}: columns already present from an earlier file: {clash}")
        keys = pd.MultiIndex.from_frame(p[KEY])
        not_in_file = int((~f0_keys.isin(keys)).sum())
        not_in_f0 = int((~keys.isin(f0_keys)).sum())
        msg = f"  {name}: {len(p)} rows; F0 openings without a row: {not_in_file}; rows not in F0: {not_in_f0}"
        log.append(msg)
        if (not_in_file or not_in_f0) and strict:
            raise ValueError(msg.strip() + " (feature file built from a different F0? rebuild it)")
        try:
            out = out.merge(p, on=KEY, how="left", validate="one_to_one")
        except pd.errors.MergeError as e:
            raise pd.errors.MergeError(f"{name}: {e}") from e
    assert len(out) == len(f0), "row count changed in join"
    assert not out.duplicated(KEY).any(), "duplicate keys after join"
    return out


def tidy_types(df: pd.DataFrame) -> pd.DataFrame:
    """Integer/flag columns that came back as float (because of NaN) -> nullable Int64."""
    for c in df.columns:
        doc = fs.COLUMN_DOCS.get(c)
        if doc and doc[2] in ("int", "flag") and pd.api.types.is_float_dtype(df[c]):
            v = df[c].dropna()
            if (v == np.round(v)).all():
                df[c] = df[c].astype("Int64")
    return df


# ---- Labels and censoring ------------------------------------------------------------
def add_labels(op: pd.DataFrame, lic: pd.DataFrame, snap: pd.Timestamp) -> pd.DataFrame:
    """E1 from the first licence's cancel date; E3 = E2 exit with the address going dark;
    E2 exit without the address going dark is censored at the E2 exit year for E3."""
    op = op.copy()
    od = pd.to_datetime(op["opening_date"])
    cutoff = snap - pd.Timedelta(days=LOOKAHEAD_DAYS)
    if lic["licence_no"].duplicated().any():
        raise ValueError("f0_licences: duplicate licence_no")
    cancel = pd.to_datetime(lic.set_index("licence_no")["cancel_date"])
    missing = ~op["licence_no"].isin(cancel.index)
    if missing.any():
        raise ValueError(f"{int(missing.sum())} opening licences not found in f0_licences.csv")
    first_cancel = op["licence_no"].map(cancel)
    e1 = first_cancel.notna() & (first_cancel <= cutoff)
    op["e1_exit"] = e1.astype(int)
    op["e1_exit_date"] = first_cancel.where(e1)
    op["e1_exit_year"] = exit_year(od, op["e1_exit_date"])

    e2 = op["e2_exit"] == 1
    e3 = e2 & (op["e3_exit_last"] == 1)
    ey = pd.to_numeric(op["exit_year"]).astype("Int64")
    op["e3_exit"] = e3.astype(int)
    op["e3_exit_date"] = pd.to_datetime(op["exit_date"]).where(e3)
    op["e3_exit_year"] = ey.where(e3)
    op["e3_censor_year"] = ey.where(e2 & ~e3)
    return op


def observed_years(opening: pd.Series, censor: pd.Series, lookahead: int = LOOKAHEAD_DAYS) -> pd.Series:
    """Number of fully resolved licence-years: largest k with
    ((C - lookahead - opening).days / 365.25) - 0.5 >= k; 0 if none; NA if no censor date."""
    opening, censor = pd.to_datetime(opening), pd.to_datetime(censor)
    t = (censor - pd.Timedelta(days=lookahead) - opening).dt.days / 365.25 - 0.5
    k = np.floor(t).clip(lower=0)
    return k.astype("Int64")


def add_censoring(op: pd.DataFrame, censor_dates: dict[str, str] = CENSOR_DATES) -> pd.DataFrame:
    op = op.copy()
    c = op["split"].map({s: pd.Timestamp(d) for s, d in censor_dates.items()})
    op["label_censor_date"] = c
    op["k_observed"] = observed_years(op["opening_date"], c)
    return op


def add_flags(op: pd.DataFrame) -> pd.DataFrame:
    op = op.copy()
    op["has_coords"] = (op["x_2952"].notna() & op["y_2952"].notna()).astype(int)
    nb = op[fs.CLUSTER] if fs.CLUSTER in op.columns else pd.Series(np.nan, index=op.index)
    op["model_eligible"] = (op["split"].isin(EVAL_SPLITS) & (op["has_coords"] == 1)
                            & nb.notna()).astype(int)
    return op


def spells(op: pd.DataFrame, definition: str, max_k: int | None = None) -> pd.DataFrame:
    """Per opening: last_k = last observed licence-year, event = 1 if the exit falls in an
    observed year (then last_k == exit year). Needs k_observed (from add_censoring)."""
    flag, ycol, ccol = LABELS[definition]
    K = op["k_observed"].astype("Float64")
    if max_k is not None:
        K = K.clip(upper=max_k)
    ev_year = pd.to_numeric(op[ycol]).astype("Float64").where(op[flag] == 1)
    stop = ev_year if ccol is None else ev_year.fillna(pd.to_numeric(op[ccol]).astype("Float64"))
    last = K.where(stop.isna() | (stop > K), stop)
    event = (ev_year.notna() & (ev_year <= K)).fillna(False)
    return pd.DataFrame({"last_k": last.fillna(0).astype(int), "event": event.astype(int)}, index=op.index)


def person_period(op: pd.DataFrame, definition: str, feature_cols: list[str],
                  max_k: int | None = None) -> pd.DataFrame:
    """One row per eligible opening per observed licence-year k = 1..last_k."""
    el = op[op["model_eligible"] == 1]
    sp = spells(el, definition, max_k)
    n = sp["last_k"].to_numpy()
    rows = el.loc[el.index.repeat(n)]
    k = rows.groupby(level=0).cumcount().to_numpy() + 1
    ev = np.repeat(sp["event"].to_numpy(), n)
    last = np.repeat(n, n)
    cols = ID_COLS + feature_cols + [fs.CLUSTER]
    pp = rows[cols].reset_index(drop=True)
    pp.insert(len(ID_COLS), "k", k)
    pp.insert(len(ID_COLS) + 1, "event", ((k == last) & (ev == 1)).astype(int))
    return pp


def sanity_checks(pp: pd.DataFrame, op: pd.DataFrame, definition: str,
                  max_k: int | None = None) -> list[tuple[str, bool]]:
    el = op[op["model_eligible"] == 1].set_index(KEY)
    sp = spells(el.reset_index(), definition, max_k)
    sp.index = el.index
    g = pp.groupby(KEY, sort=False)
    per = pd.DataFrame({"n": g.size(), "kmax": g["k"].max(), "kmin": g["k"].min(), "ev": g["event"].sum()})
    ev_rows = pp[pp["event"] == 1]
    lim = el["k_observed"].reindex(pd.MultiIndex.from_frame(pp[KEY])).astype("int64").to_numpy()
    if max_k is not None:
        lim = np.minimum(lim, max_k)
    checks = [
        ("each business has at most one event", bool((per["ev"] <= 1).all())),
        ("the event is on the business's last row",
         bool((ev_rows["k"].to_numpy() == per.loc[pd.MultiIndex.from_frame(ev_rows[KEY]), "kmax"].to_numpy()).all())),
        ("rows are k = 1..n with no gaps", bool(((per["kmin"] == 1) & (per["kmax"] == per["n"])).all())),
        ("no row with k beyond the censor rule (k <= k_observed)", bool((pp["k"].to_numpy() <= lim).all())),
        ("only eligible model-split openings have rows",
         bool(pp["split"].isin(EVAL_SPLITS).all() and per.index.isin(el.index).all())),
        ("rows per business == last_k", bool((per["n"] == sp.loc[per.index, "last_k"]).all())
         and int(sp["last_k"].sum()) == len(pp)),
        ("events == openings whose exit falls in an observed year", int(pp["event"].sum()) == int(sp["event"].sum())),
    ]
    return checks


# ---- Report and dictionary -----------------------------------------------------------
def build_report(op: pd.DataFrame, pps: dict[str, pd.DataFrame], feature_cols: list[str],
                 checks: dict[str, list[tuple[str, bool]]], join_log: list[str], snap: pd.Timestamp,
                 max_k: int | None) -> list[str]:
    r = [f"Final dataset report  (SNAPSHOT_DATE {snap.date()})",
         f"censor dates: {CENSOR_DATES}, {PRODUCTION} = snapshot; look-ahead {LOOKAHEAD_DAYS} d; max_k = {max_k}", "",
         "INPUTS"] + join_log + [""]
    r.append(f"openings: {len(op)}")
    t = op.groupby("split").agg(openings=("licence_no", "size"), has_coords=("has_coords", "sum"),
                                nbhd=(fs.CLUSTER, lambda s: int(s.notna().sum())),
                                eligible=("model_eligible", "sum"))
    r += ["rows per split:", t.to_string(), ""]
    m = op[op["split"].isin(EVAL_SPLITS)]
    r.append("ELIGIBILITY LOSSES (model splits)")
    r.append(f"  no coordinates: {int((m['has_coords'] == 0).sum())}")
    r.append(f"  coordinates but no nbhd140_id: {int(((m['has_coords'] == 1) & m[fs.CLUSTER].isna()).sum())}")
    r.append(f"  eligible: {int(m['model_eligible'].sum())} of {len(m)}")
    el = op[op["model_eligible"] == 1]
    z = el[el["k_observed"] == 0].groupby("split").size().reindex(EVAL_SPLITS, fill_value=0)
    r.append("  eligible openings with zero resolved licence-years (no rows): "
             + ", ".join(f"{s} {int(v)}" for s, v in z.items()))
    r.append("  k_observed distribution among eligible openings:\n"
             + pd.crosstab(el["split"], el["k_observed"]).to_string())
    r += ["", "EXIT LABELS (all openings, snapshot-based, before split censoring)"]
    lab = op.groupby("split")[["e2_exit", "e1_exit", "e3_exit"]].sum()
    lab["e3_censored_at_e2_exit"] = op.groupby("split")["e3_censor_year"].apply(lambda s: int(s.notna().sum()))
    r.append(lab.to_string())

    for d, pp in pps.items():
        r += ["", f"PERSON-PERIOD {d.upper()}  (person_period_{d}.csv)"]
        s = pp.groupby("split").agg(businesses=("k", lambda x: int((x == 1).sum())),
                                    person_years=("k", "size"), events=("event", "sum"))
        s["events_per_person_year"] = (s["events"] / s["person_years"]).round(4)
        r.append(s.reindex(EVAL_SPLITS).to_string())
        r.append(f"total rows {len(pp)}, events {int(pp['event'].sum())}")
        h = pp.groupby(["split", "k"])["event"].agg(at_risk="size", events="sum")
        h["hazard"] = (h["events"] / h["at_risk"]).round(4)
        r.append("exit hazard by licence-year k:\n" + h.to_string())
        r.append("sanity checks:")
        r += [f"  [{'ok' if ok else 'FAIL'}] {name}" for name, ok in checks[d]]

    r += ["", "MISSING VALUES per model column among eligible openings (by split)"]
    cols = [c for c in feature_cols + [fs.CLUSTER] if c in op.columns]
    miss = el.groupby("split")[cols].apply(lambda g: g.isna().sum()).T
    r.append(miss.to_string())
    absent = [c for c in fs.ALL_MODEL_COLUMNS if c not in op.columns]
    if absent:
        r.append(f"model columns ABSENT (feature file missing): {absent}")
    return r


def write_data_dictionary(path: Path, openings_cols: list[str], pp_cols: list[str],
                          missing_files: list[str]) -> None:
    contract_open = (fs.F0_COLUMNS + LABEL_COLS + FLAG_COLS
                     + [c for _, cols in fs.FEATURE_FILES.values() for c in cols])
    contract_pp = ID_COLS + ["k", "event"] + fs.ALL_MODEL_COLUMNS + [fs.CLUSTER]
    cols = list(dict.fromkeys(contract_open + contract_pp + openings_cols + pp_cols))
    undocumented = [c for c in cols if c not in fs.COLUMN_DOCS]
    if undocumented:
        raise ValueError(f"columns without COLUMN_DOCS entries: {undocumented}")
    src = {fid: f for f, (fid, _) in fs.FEATURE_FILES.items()}
    src.update({"F0": fs.F0_FILE, "labels": "build_dataset.py", "flags": "build_dataset.py",
                "person-period": "build_dataset.py"})
    L = ["# Data dictionary", "",
         "Generated by `data_prep/build_dataset.py` from `data_prep/feature_sets.py` (COLUMN_DOCS). "
         "Do not edit by hand.", "",
         "Tables: `data/final/openings.csv` (one row per opening, all columns marked O) and "
         "`data/final/person_period_{e2,e1,e3}.csv` (one row per eligible opening per observed "
         "licence-year, columns marked P; features are raw, untransformed).", ""]
    if missing_files:
        L += [f"Feature files missing at the last build (their columns are absent from the tables): "
              f"{', '.join('`' + f + '`' for f in missing_files)}.", ""]
    L += ["## Feature sets", "",
          f"- **baseline** (business only): {', '.join(f'`{c}`' for c in fs.BASELINE)}",
          f"- **full** = baseline + groups {', '.join(f'`{g}`' for g in fs.FULL_GROUPS)}"]
    for g, gc in fs.LOCATION_GROUPS.items():
        note = " (toggle only, not in full)" if g in fs.FULL_EXCLUDED_GROUPS else ""
        L.append(f"- location group `{g}`{note}: {', '.join(f'`{c}`' for c in gc)}")
    for g, gc in fs.SENSITIVITY_GROUPS.items():
        L.append(f"- sensitivity group `{g}` (never in the main model): {', '.join(f'`{c}`' for c in gc)}")
    L += [f"- cluster for standard errors: `{fs.CLUSTER}`",
          f"- baseline hazard: one dummy per licence-year k (`{fs.K_PREFIX}1`, `{fs.K_PREFIX}2`, ...), no intercept",
          "", "## Transforms (model_data.py; z-scores fitted on train rows only)", "",
          "| Column | Transform | z-score |", "|---|---|---|"]
    for c in fs.ALL_MODEL_COLUMNS:
        t = fs.TRANSFORMS[c]
        kind = t["kind"]
        if kind == "categorical":
            lv = fs.CATEGORICAL_LEVELS[c]
            kind = f"one-hot, reference `{lv[0]}` (levels {', '.join(lv)})"
        L.append(f"| `{c}` | {kind} | {'yes' if t['scale'] else 'no'} |")
    sections: dict[str, list[str]] = {}
    for c in cols:
        sections.setdefault(fs.COLUMN_DOCS[c][0], []).append(c)
    order = fs.DOC_SECTIONS + [s for s in sections if s not in fs.DOC_SECTIONS]
    for s in order:
        if s not in sections:
            continue
        L += ["", f"## {s} ({src.get(s, '')})", "",
              "| Column | In | Group | Type | Description | Unit / values |", "|---|---|---|---|---|---|"]
        for c in sections[s]:
            _, group, typ, desc, unit = fs.COLUMN_DOCS[c]
            where = "/".join(x for x, ok in (("O", c in contract_open), ("P", c in contract_pp)) if ok)
            L.append(f"| `{c}` | {where} | {group} | {typ} | {desc} | {unit} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ---- Main ------------------------------------------------------------------------------
def load_inputs(feat_dir: Path, allow_missing: bool, log: list[str]):
    f0_path, lic_path = feat_dir / fs.F0_FILE, feat_dir / fs.LICENCES_FILE
    for p in (f0_path, lic_path):
        if not p.exists():
            raise FileNotFoundError(f"{p.name} missing: run data_prep/f0_openings.py first")
    f0 = select_contract(read_table(f0_path), fs.F0_FILE, [c for c in fs.F0_COLUMNS if c not in KEY], log)
    lic = pd.read_csv(lic_path, dtype={"licence_no": str}, usecols=["licence_no", "cancel_date"])
    parts, missing = [], []
    for name, (fid, cols) in fs.FEATURE_FILES.items():
        p = feat_dir / name
        if not p.exists():
            if allow_missing and name not in fs.REQUIRED_FILES:
                msg = f"{name} ({fid}) missing: skipped (--allow-missing)"
                warnings.warn(msg, stacklevel=1)
                log.append(f"  WARNING {msg}")
                missing.append(name)
                continue
            raise FileNotFoundError(f"{name} ({fid}) missing in {feat_dir}; run its script "
                                    f"(or pass --allow-missing for development)")
        parts.append((name, select_contract(read_table(p), name, cols, log)))
    return f0, lic, parts, missing


def build(feat_dir: Path = FEAT, out_dir: Path = FINAL, dictionary: Path | None = DICTIONARY,
          allow_missing: bool = False, max_k: int | None = None, snap: pd.Timestamp | None = None):
    snap = snap if snap is not None else snapshot_date()
    log: list[str] = []
    f0, lic, parts, missing = load_inputs(feat_dir, allow_missing, log)
    op = join_features(f0, parts, strict=not allow_missing, log=log)
    op = add_labels(op, lic, snap)
    op = add_censoring(op, {**CENSOR_DATES, PRODUCTION: str(snap.date())})
    op = add_flags(op)
    op = tidy_types(op)
    if fs.CLUSTER in op.columns:
        op[fs.CLUSTER] = pd.to_numeric(op[fs.CLUSTER]).astype("Int64")

    feat_cols = [c for c in fs.ALL_MODEL_COLUMNS if c in op.columns]
    other = [c for c in op.columns if c not in fs.F0_COLUMNS + LABEL_COLS + FLAG_COLS]
    op = op[fs.F0_COLUMNS + LABEL_COLS + FLAG_COLS + other]

    pps, checks = {}, {}
    for d in DEFINITIONS:
        pps[d] = person_period(op, d, feat_cols, max_k)
        checks[d] = sanity_checks(pps[d], op, d, max_k)

    out_dir.mkdir(parents=True, exist_ok=True)
    op.to_csv(out_dir / "openings.csv", index=False, date_format="%Y-%m-%d")
    for d, pp in pps.items():
        pp.to_csv(out_dir / f"person_period_{d}.csv", index=False)
    rep = build_report(op, pps, feat_cols, checks, log, snap, max_k)
    (out_dir / "dataset_report.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")
    if dictionary is not None:
        write_data_dictionary(dictionary, list(op.columns), list(pps["e2"].columns), missing)
    failed = [f"{d}: {n}" for d, cs in checks.items() for n, ok in cs if not ok]
    if failed:
        raise AssertionError("sanity checks failed: " + "; ".join(failed))
    return op, pps, rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--allow-missing", action="store_true",
                    help="skip missing feature files with a warning (development only)")
    ap.add_argument("--max-k", type=int, default=None, help="cap licence-years at this k")
    a = ap.parse_args(argv)
    _, _, rep = build(allow_missing=a.allow_missing, max_k=a.max_k)
    print("\n".join(rep))
    print(f"\nwrote {FINAL.relative_to(ROOT)}/ and {DICTIONARY.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
