"""F2: chain flag and operator history of each opening, as of the opening date d.

Chain (project decision): the opening's cleaned operating name held a food licence (any year,
f0_licences) at >= 5 distinct OTHER building keys, issued before d.
  n_chain_other_addr = distinct building_key != own building_key, same operating name, issued < d
  is_chain           = n_chain_other_addr >= CHAIN_MIN

Operator history (project decision): the opening's cleaned client (owner) name, matched to food
licences of OTHER businesses (business_id differs), counting licences issued before d and, of
those, cancellations dated before d.

Names come from the raw licence file and are cleaned with clean_name exactly as in F0. Empty
cleaned names never match. Owner names are used for matching only: never written or printed.
Output: data/features/f2_operator_history.csv (+ f2_report.txt)
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FEAT, FOOD_CATEGORIES, RAW, clean_name, write_report  # noqa: E402

CHAIN_MIN = 5
KEY = ["licence_no", "opening_date"]
OUT_COLS = ["licence_no", "opening_date", "n_chain_other_addr", "is_chain", "n_operator_prior_licences",
            "n_operator_prior_cancels", "operator_has_prior_licence", "operator_has_prior_cancel",
            "operator_name_missing"]


def load_names(lic: pd.DataFrame) -> pd.DataFrame:
    """Add op_clean / cl_clean to f0_licences from the raw licence file (in memory only)."""
    raw = pd.read_csv(RAW / "business_licences" / "business_licences.csv", dtype=str,
                      usecols=["Licence No.", "Category", "Operating Name", "Client Name"])
    raw = raw[raw["Category"].isin(FOOD_CATEGORIES)]
    raw = raw.assign(licence_no=raw["Licence No."].str.strip())
    raw = raw[raw["licence_no"].isin(lic["licence_no"])]
    assert raw["licence_no"].is_unique, "licence number repeated among food licences"
    names = pd.DataFrame({"licence_no": raw["licence_no"].values,
                          "op_clean": raw["Operating Name"].map(clean_name).values,
                          "cl_clean": raw["Client Name"].map(clean_name).values})
    out = lic.merge(names, on="licence_no", how="left", validate="1:1")
    assert out["op_clean"].notna().all(), "f0 licence missing from the raw file"
    return out


def chain_pairs(op: pd.DataFrame, lic: pd.DataFrame) -> pd.DataFrame:
    """(opening, licence) pairs that count toward n_chain_other_addr."""
    o = op.loc[op["op_clean"] != "", KEY + ["building_key", "op_clean"]]
    n = lic.loc[lic["op_clean"] != "", ["licence_no", "building_key", "issued", "op_clean"]]
    p = o.merge(n, on="op_clean", suffixes=("", "_n"))
    keep = (p["issued"] < p["opening_date"]) & (p["building_key_n"] != p["building_key"])
    return p[keep]


def operator_pairs(op: pd.DataFrame, lic: pd.DataFrame) -> pd.DataFrame:
    """(opening, licence) pairs that count toward n_operator_prior_licences."""
    o = op.loc[op["cl_clean"] != "", KEY + ["business_id", "building_key", "cl_clean"]]
    n = lic.loc[lic["cl_clean"] != "", ["licence_no", "business_id", "building_key", "issued",
                                         "cancel_date", "cl_clean"]]
    p = o.merge(n, on="cl_clean", suffixes=("", "_n"))
    keep = (p["issued"] < p["opening_date"]) & (p["business_id_n"] != p["business_id"])
    p = p[keep].copy()
    p["cancel_before"] = (p["cancel_date"] < p["opening_date"]).fillna(False)
    return p


def compute(op: pd.DataFrame, lic: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """op: openings with licence_no, opening_date, business_id, building_key.
    lic: food licences with licence_no, business_id, building_key, issued, cancel_date,
    op_clean, cl_clean. The opening's names are those of its first licence (op.licence_no)."""
    names = lic.set_index("licence_no")[["op_clean", "cl_clean"]]
    op = op[KEY + ["business_id", "building_key"]].copy()
    op["op_clean"] = op["licence_no"].map(names["op_clean"]).fillna("")
    op["cl_clean"] = op["licence_no"].map(names["cl_clean"]).fillna("")

    cp = chain_pairs(op, lic)
    pp = operator_pairs(op, lic)
    n_chain = cp.groupby(KEY)["building_key_n"].nunique().rename("n_chain_other_addr")
    g = pp.groupby(KEY)
    n_lic = g.size().rename("n_operator_prior_licences")
    n_can = g["cancel_before"].sum().rename("n_operator_prior_cancels")

    out = op[KEY].merge(n_chain, on=KEY, how="left").merge(n_lic, on=KEY, how="left") \
                 .merge(n_can, on=KEY, how="left")
    cnt = ["n_chain_other_addr", "n_operator_prior_licences", "n_operator_prior_cancels"]
    out[cnt] = out[cnt].fillna(0).astype(int)
    out["is_chain"] = (out["n_chain_other_addr"] >= CHAIN_MIN).astype(int)
    out["operator_has_prior_licence"] = (out["n_operator_prior_licences"] >= 1).astype(int)
    out["operator_has_prior_cancel"] = (out["n_operator_prior_cancels"] >= 1).astype(int)
    out["operator_name_missing"] = (op["cl_clean"].values == "").astype(int)
    out["operating_name_missing"] = (op["op_clean"].values == "").astype(int)
    return out, cp, pp


def check_as_of(cp: pd.DataFrame, pp: pd.DataFrame) -> None:
    assert (cp["issued"] < cp["opening_date"]).all()
    assert (cp["building_key_n"] != cp["building_key"]).all()
    assert (pp["issued"] < pp["opening_date"]).all()
    assert (pp["business_id_n"] != pp["business_id"]).all()
    c = pp[pp["cancel_before"]]
    assert (c["cancel_date"] < c["opening_date"]).all()


def pct(s: pd.Series) -> str:
    return f"{s.mean():.1%}"


def main() -> None:
    op = pd.read_csv(FEAT / "f0_openings.csv", parse_dates=["opening_date"], dtype={"licence_no": str})
    lic = pd.read_csv(FEAT / "f0_licences.csv", parse_dates=["issued", "cancel_date"],
                      dtype={"licence_no": str})
    lic = load_names(lic)
    full, cp, pp = compute(op, lic)
    check_as_of(cp, pp)
    out = full[OUT_COLS]
    assert len(out) == len(op) and not out.duplicated(KEY).any()
    assert (out[KEY].values == op[KEY].values).all()
    assert (out["n_operator_prior_cancels"] <= out["n_operator_prior_licences"]).all()

    numbered = lic.set_index("licence_no")["cl_clean"].reindex(op["licence_no"]).str.match(r"^\d+ ONTARIO\b")
    same_bldg = pp["building_key_n"] == pp["building_key"]
    ch = out["n_chain_other_addr"]
    rep = ["F2 report (chain flag and operator history)", f"rows: {len(out)} (F0 openings: {len(op)})",
           f"missing values: {int(out.isna().sum().sum())}",
           f"food licences with names joined from the raw file: {len(lic)}", "",
           "NAMES (first licence of each opening)",
           f"  empty cleaned client name (operator_name_missing = 1): {int(full['operator_name_missing'].sum())}",
           f"  empty cleaned operating name (chain count set to 0): {int(full['operating_name_missing'].sum())}",
           f"  all food licences: empty client {int((lic['cl_clean'] == '').sum())}, "
           f"empty operating {int((lic['op_clean'] == '').sum())} of {len(lic)}",
           f"  client name is a numbered Ontario company: {numbered.mean():.1%} of openings", "",
           "CHAIN (operating name licensed at >= 5 other building keys before d)",
           f"  is_chain = 1: {int(out['is_chain'].sum())} ({pct(out['is_chain'])})"
           f"   proposal, older licence-level definition: 14.8%",
           f"  n_chain_other_addr >= 1: {pct(ch >= 1)}; mean {ch.mean():.2f}, median {ch.median():.0f}, "
           f"p90 {ch.quantile(.9):.0f}, p99 {ch.quantile(.99):.0f}, max {ch.max()}",
           "  distribution of n_chain_other_addr (binned):",
           pd.cut(ch, [-1, 0, 1, 2, 4, 9, 24, 49, 99, 10**6],
                  labels=["0", "1", "2", "3-4", "5-9", "10-24", "25-49", "50-99", "100+"])
           .value_counts().sort_index().to_string(),
           "  most frequent non-zero chain counts (count: openings):",
           ch[ch > 0].value_counts().head(15).to_string(),
           f"  distinct operating names among chain openings: "
           f"{full.loc[out['is_chain'] == 1, 'licence_no'].map(lic.set_index('licence_no')['op_clean']).nunique()}",
           "",
           "OPERATOR HISTORY (same client name, other businesses, before d)",
           f"  operator_has_prior_licence = 1: {int(out['operator_has_prior_licence'].sum())} "
           f"({pct(out['operator_has_prior_licence'])})   proposal, older licence-level definition: 30.2%",
           f"  operator_has_prior_cancel = 1: {int(out['operator_has_prior_cancel'].sum())} "
           f"({pct(out['operator_has_prior_cancel'])})",
           f"  n_operator_prior_licences: mean {out['n_operator_prior_licences'].mean():.2f}, "
           f"p90 {out['n_operator_prior_licences'].quantile(.9):.0f}, p99 "
           f"{out['n_operator_prior_licences'].quantile(.99):.0f}, max {out['n_operator_prior_licences'].max()}",
           f"  n_operator_prior_cancels: mean {out['n_operator_prior_cancels'].mean():.2f}, "
           f"max {out['n_operator_prior_cancels'].max()}",
           "  distribution of n_operator_prior_licences (capped at 10+):",
           out["n_operator_prior_licences"].clip(upper=10).value_counts().sort_index()
           .rename(index={10: "10+"}).to_string(),
           f"  counted prior licences at the opening's own building (earlier business there): "
           f"{same_bldg.mean():.1%} of {len(pp)} pairs",
           f"  prior licence among chain openings: {pct(out.loc[out['is_chain'] == 1, 'operator_has_prior_licence'])}; "
           f"non-chain: {pct(out.loc[out['is_chain'] == 0, 'operator_has_prior_licence'])}",
           "", "BY SPLIT (share = 1)"]
    by = out.assign(split=op["split"].values).groupby("split")
    tab = pd.DataFrame({"n": by.size(), "is_chain": by["is_chain"].mean(),
                        "prior_licence": by["operator_has_prior_licence"].mean(),
                        "prior_cancel": by["operator_has_prior_cancel"].mean(),
                        "client_name_missing": by["operator_name_missing"].mean()})
    tab = tab.reindex([s for s in ["train", "validate", "test", "unused", "production"] if s in tab.index])
    rep.append(tab.round(3).to_string())
    rep += ["", "BY OPENING YEAR (share = 1; history window grows with time, so later years can score higher)"]
    by = out.groupby(out["opening_date"].dt.year)
    rep.append(pd.DataFrame({"is_chain": by["is_chain"].mean(),
                             "prior_licence": by["operator_has_prior_licence"].mean(),
                             "prior_cancel": by["operator_has_prior_cancel"].mean()}).round(3).to_string())
    rep += ["", "E2 exit rate by flag (descriptive only):",
            f"  chain {pct(op.loc[out['is_chain'] == 1, 'e2_exit'])} vs non-chain "
            f"{pct(op.loc[out['is_chain'] == 0, 'e2_exit'])}",
            f"  prior licence {pct(op.loc[out['operator_has_prior_licence'] == 1, 'e2_exit'])} vs none "
            f"{pct(op.loc[out['operator_has_prior_licence'] == 0, 'e2_exit'])}",
            f"  prior cancel {pct(op.loc[out['operator_has_prior_cancel'] == 1, 'e2_exit'])} vs none "
            f"{pct(op.loc[out['operator_has_prior_cancel'] == 0, 'e2_exit'])}"]

    out.to_csv(FEAT / "f2_operator_history.csv", index=False, date_format="%Y-%m-%d")
    write_report("f2_report.txt", rep)
    print("\n".join(rep))


if __name__ == "__main__":
    main()
