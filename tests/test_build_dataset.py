import numpy as np
import pandas as pd
import pytest

import build_dataset as bd
import feature_sets as fs
from model_data import DesignTransformer, load_model_data, opening_frame

SNAP = pd.Timestamp("2026-12-03")
TRAIN_C = pd.Timestamp(bd.CENSOR_DATES["train"])


def f0_rows(rows):
    """rows: (licence_no, opening_date, split, exit_date or None, e3_exit_last)."""
    df = pd.DataFrame(rows, columns=["licence_no", "opening_date", "split", "exit_date", "e3_exit_last"])
    od = pd.to_datetime(df["opening_date"])
    ex = pd.to_datetime(df["exit_date"])
    n = len(df)
    df["business_id"] = df["licence_no"]
    df["category"] = "EATING OR DRINKING ESTABLISHMENT"
    df["address_clean"] = [f"{i} TEST ST" for i in range(n)]
    df["address_point_id"] = [str(i) for i in range(n)]
    df["building_key"] = "AP" + df["address_point_id"]
    df["x_2952"], df["y_2952"], df["lat"], df["lon"] = 1.0, 2.0, 43.7, -79.4
    df["ward"], df["geocode_method"], df["matched_exact"], df["n_licences"] = 1, "exact", 1, 1
    df["last_cancel_date"] = df["exit_date"]
    df["e2_exit"] = ex.notna().astype(int)
    df["exit_year"] = bd.exit_year(od, ex)
    df["e1_exit_last"] = df["e2_exit"]
    df["e3_exit_last"] = df["e3_exit_last"].fillna(0).astype(int)
    return df[fs.F0_COLUMNS]


def labelled(f0, lic=None):
    if lic is None:
        lic = pd.DataFrame({"licence_no": f0["licence_no"], "cancel_date": f0["exit_date"]})
    op = bd.add_censoring(bd.add_labels(f0, lic, SNAP))
    op["nbhd140_id"] = 1
    return bd.add_flags(op)


def pp_rows(pp, lic):
    r = pp[pp["licence_no"] == lic]
    return r["k"].tolist(), r["event"].tolist()


# ---- person-period expansion -----------------------------------------------------------
def test_exit_in_year_2():
    op = labelled(f0_rows([("A", "2010-03-01", "train", "2011-12-01", 0)]))
    assert op.loc[0, "exit_year"] == 2 and op.loc[0, "k_observed"] == 4
    pp = bd.person_period(op, "e2", [])
    assert pp_rows(pp, "A") == ([1, 2], [0, 1])


def test_survivor_censored_at_c_contributes_only_resolved_years():
    op = labelled(f0_rows([
        ("S", "2013-03-01", "train", None, 0),          # no exit: K = 1 under the 2016-01-01 censor
        ("L", "2013-03-01", "train", "2015-12-01", 0),  # exits in year 3, not yet resolved at C
    ]))
    assert op["k_observed"].tolist() == [1, 1]
    pp = bd.person_period(op, "e2", [])
    assert pp_rows(pp, "S") == ([1], [0])
    assert pp_rows(pp, "L") == ([1], [0])


def test_resolution_threshold_boundary():
    lim = TRAIN_C - pd.Timedelta(days=bd.LOOKAHEAD_DAYS)        # C - 180 d
    # year 1 is resolved iff days / 365.25 - 0.5 >= 1  <=>  days >= 547.875  <=>  days >= 548
    at = (lim - pd.Timedelta(days=548)).strftime("%Y-%m-%d")
    before = (lim - pd.Timedelta(days=547)).strftime("%Y-%m-%d")
    op = labelled(f0_rows([("IN", at, "train", None, 0), ("OUT", before, "train", None, 0)]))
    assert op["k_observed"].tolist() == [1, 0]
    pp = bd.person_period(op, "e2", [])
    assert pp_rows(pp, "IN") == ([1], [0])
    assert pp_rows(pp, "OUT") == ([], [])
    # year 2 boundary: 913.125 days -> 914 resolves k = 2, 913 does not
    k = bd.observed_years(pd.Series([lim - pd.Timedelta(days=914), lim - pd.Timedelta(days=913)]),
                          pd.Series([TRAIN_C, TRAIN_C]))
    assert k.tolist() == [2, 1]


def test_max_k_caps_rows():
    op = labelled(f0_rows([("A", "2010-03-01", "train", None, 0), ("B", "2010-03-01", "train", "2013-06-01", 0)]))
    pp = bd.person_period(op, "e2", [], max_k=2)
    assert pp_rows(pp, "A") == ([1, 2], [0, 0])
    assert pp_rows(pp, "B") == ([1, 2], [0, 0])       # exit in year 4, beyond the cap
    assert all(ok for _, ok in bd.sanity_checks(pp, op, "e2", max_k=2))


def test_unused_and_ineligible_get_no_rows():
    f0 = f0_rows([("U", "2018-03-01", "unused", None, 0), ("N", "2010-03-01", "train", None, 0)])
    f0.loc[1, ["x_2952", "y_2952"]] = np.nan
    op = labelled(f0)
    assert op["model_eligible"].tolist() == [0, 0]
    assert len(bd.person_period(op, "e2", [])) == 0


# ---- E3 and E1 labels ------------------------------------------------------------------
def test_e3_censored_at_e2_exit():
    op = labelled(f0_rows([
        ("DARK", "2010-03-01", "train", "2011-12-01", 1),   # E2 exit, address goes dark -> E3 event
        ("TAKEN", "2010-03-01", "train", "2011-12-01", 0),  # E2 exit, another food business moved in
    ]))
    assert op["e3_exit"].tolist() == [1, 0]
    assert pd.isna(op.loc[0, "e3_censor_year"]) and op.loc[1, "e3_censor_year"] == 2
    pp = bd.person_period(op, "e3", [])
    assert pp_rows(pp, "DARK") == ([1, 2], [0, 1])
    assert pp_rows(pp, "TAKEN") == ([1, 2], [0, 0])     # observed through the exit year, no event
    assert all(ok for _, ok in bd.sanity_checks(pp, op, "e3"))


def test_e1_uses_first_licence_cancel_date():
    f0 = f0_rows([("L1", "2010-03-01", "train", "2013-06-01", 0),
                  ("R1", "2010-03-01", "train", None, 0)])
    lic = pd.DataFrame({"licence_no": ["L1", "L2", "R1"],
                        "cancel_date": ["2011-02-01", "2013-06-01",
                                        (SNAP - pd.Timedelta(days=100)).strftime("%Y-%m-%d")]})
    op = labelled(f0, lic)
    a, r = op.iloc[0], op.iloc[1]
    assert a["e1_exit"] == 1 and a["e1_exit_date"] == pd.Timestamp("2011-02-01")
    assert a["e1_exit_year"] == 1 and a["exit_year"] == 3      # E1 earlier than E2
    assert r["e1_exit"] == 0 and pd.isna(r["e1_exit_date"])     # cancelled < 180 d before snapshot
    pp = bd.person_period(op, "e1", [])
    assert pp_rows(pp, "L1") == ([1], [1])


# ---- joining -----------------------------------------------------------------------------
def test_join_fails_on_duplicated_key():
    f0 = f0_rows([("A", "2010-03-01", "train", None, 0), ("B", "2010-04-01", "train", None, 0)])
    feat = pd.DataFrame({"licence_no": ["A", "A", "B"], "opening_date": ["2010-03-01"] * 2 + ["2010-04-01"],
                         "is_eating": [1, 0, 1]})
    with pytest.raises(pd.errors.MergeError):
        bd.join_features(f0, [("f1_category.csv", feat)], strict=False)


def test_join_keeps_rows_and_flags_key_mismatch():
    f0 = f0_rows([("A", "2010-03-01", "train", None, 0), ("B", "2010-04-01", "train", None, 0)])
    feat = pd.DataFrame({"licence_no": ["A"], "opening_date": ["2010-03-01"], "is_eating": [1]})
    with pytest.raises(ValueError, match="without a row"):
        bd.join_features(f0, [("f1_category.csv", feat)], strict=True)
    out = bd.join_features(f0, [("f1_category.csv", feat)], strict=False)
    assert len(out) == 2 and pd.isna(out.loc[1, "is_eating"])


def write_feature_dir(d, f0, extra=None):
    d.mkdir(parents=True, exist_ok=True)
    f0.to_csv(d / fs.F0_FILE, index=False)
    pd.DataFrame({"licence_no": f0["licence_no"], "cancel_date": f0["exit_date"]}).to_csv(d / fs.LICENCES_FILE, index=False)
    key = f0[fs.KEY]
    f7 = key.assign(former_municipality="Toronto", is_core=1, nbhd140_id=np.arange(len(f0)) % 3 + 1,
                    nbhd140_name="X", region_flag="exact")
    f7.to_csv(d / "f7_region.csv", index=False)
    for name, frame in (extra or {}).items():
        key.join(frame).to_csv(d / name, index=False)


def test_missing_feature_file_fails_unless_allowed(tmp_path):
    f0 = f0_rows([("A", "2010-03-01", "train", None, 0)])
    write_feature_dir(tmp_path / "feat", f0)
    kw = dict(feat_dir=tmp_path / "feat", out_dir=tmp_path / "final", dictionary=None, snap=SNAP)
    with pytest.raises(FileNotFoundError):
        bd.build(**kw)
    with pytest.warns(UserWarning, match="missing"):
        op, pps, _ = bd.build(allow_missing=True, **kw)
    assert len(op) == 1 and (tmp_path / "final" / "person_period_e2.csv").exists()


# ---- leakage: transformer fitted on train only --------------------------------------------
def test_transformer_statistics_come_from_train_rows(tmp_path):
    rng = np.random.default_rng(610)
    rows = ([(f"T{i}", "2010-03-01", "train", "2011-12-01" if i % 3 == 0 else None, 0) for i in range(30)]
            + [(f"V{i}", "2015-02-01", "validate", None, 0) for i in range(10)]
            + [(f"S{i}", "2016-02-01", "test", None, 0) for i in range(10)])
    f0 = f0_rows(rows)
    is_train = f0["split"] == "train"
    prior = np.where(is_train, rng.integers(0, 3, len(f0)), rng.integers(50, 100, len(f0)))
    f2 = pd.DataFrame({c: 0 for c in fs.FEATURE_FILES["f2_operator_history.csv"][1]}, index=f0.index)
    f2["n_operator_prior_licences"] = prior
    year = pd.to_datetime(f0["opening_date"]).dt.year
    f3 = pd.DataFrame({"opening_month": 2, "opening_season": np.where(is_train, "Winter", "Summer"),
                       "opening_year": year, "opening_year_c": year - 2010})
    extra = {"f2_operator_history.csv": f2, "f3_opening_time.csv": f3}
    write_feature_dir(tmp_path / "feat", f0, extra)
    with pytest.warns(UserWarning):
        bd.build(feat_dir=tmp_path / "feat", out_dir=tmp_path / "final", dictionary=tmp_path / "dd.md",
                 allow_missing=True, snap=SNAP)

    feats = ["n_operator_prior_licences", "opening_season", "opening_year_c"]
    md = load_model_data("e2", feats, sample=None, final_dir=tmp_path / "final")
    pp = pd.read_csv(tmp_path / "final" / "person_period_e2.csv")
    tr = pp[pp["split"] == "train"]
    v = np.log1p(tr["n_operator_prior_licences"].astype(float))
    assert md.transformer.means["n_operator_prior_licences"] == pytest.approx(v.mean())
    assert md.transformer.sds["n_operator_prior_licences"] == pytest.approx(v.std(ddof=0))
    all_v = np.log1p(pp["n_operator_prior_licences"].astype(float))
    assert md.transformer.means["n_operator_prior_licences"] != pytest.approx(all_v.mean())
    assert md.train.X["n_operator_prior_licences"].mean() == pytest.approx(0, abs=1e-9)
    assert md.validate.X["n_operator_prior_licences"].mean() > 5          # not re-centred on validate
    # design: k dummies from train, no intercept, Winter is the reference level
    assert md.transformer.k_levels == sorted(tr["k"].unique().tolist())
    assert "opening_season_Winter" not in md.train.X.columns
    assert md.validate.X["opening_season_Summer"].eq(1).all()
    assert "opening_year_c" in md.train.X.columns and md.train.X["opening_year_c"].eq(0).all()
    # evaluation frame: one row per opening with at least one observed licence-year
    ev = opening_frame("e2", final_dir=tmp_path / "final")
    assert len(ev) == 50 and ev.groupby("split")["time"].min().ge(1).all()
    t = ev[ev["split"] == "train"]
    assert t["exit_by_h2"].sum() == 10 and t["known_h2"].all()
    assert (tmp_path / "dd.md").read_text(encoding="utf-8").count("| `n_operator_prior_licences` |") >= 1


def test_transformer_requires_fit_and_rejects_unseen_k():
    df = pd.DataFrame({"k": [1, 1, 2], "is_chain": [0, 1, 0]})
    t = DesignTransformer(["is_chain"])
    with pytest.raises(RuntimeError):
        t.transform(df)
    t.fit(df)
    with pytest.raises(ValueError, match="not seen in train"):
        t.transform(pd.DataFrame({"k": [3], "is_chain": [0]}))



def test_transformer_extra_terms_are_fitted_on_train_only():
    tr = pd.DataFrame({"k": [1, 1, 1, 1], "is_eating": [0, 1, 0, 1], "n_food_same_addr": [0, 1, 3, 50]})
    t = DesignTransformer(["is_eating", "n_food_same_addr"],
                          extra={"caps": {"n_food_same_addr": 3}, "squares": ["n_food_same_addr"],
                                 "interactions": [("is_eating", "n_food_same_addr")]}).fit(tr)
    X = t.transform(tr)
    assert t.means["n_food_same_addr"] == pytest.approx(np.log1p([0, 1, 3, 3]).mean())   # cap before log
    assert np.allclose(X["n_food_same_addr^2"], X["n_food_same_addr"] ** 2)
    assert np.allclose(X["is_eating*n_food_same_addr"], X["is_eating"] * X["n_food_same_addr"])
    new = t.transform(pd.DataFrame({"k": [1], "is_eating": [1], "n_food_same_addr": [999]}))
    assert new["n_food_same_addr"].iloc[0] == pytest.approx(X["n_food_same_addr"].iloc[3])  # capped like train
    assert list(DesignTransformer(["is_eating"]).fit(tr).transform(tr).columns) == ["k_1", "is_eating"]
    with pytest.raises(ValueError, match="not in the feature set"):
        DesignTransformer(["is_eating"], extra={"squares": ["pop_density"]})


# ---- feature sets --------------------------------------------------------------------------
def test_feature_sets():
    assert fs.resolve_feature_set("baseline") == fs.BASELINE
    full = fs.resolve_feature_set("full")
    assert "n_other_cat_0_250m" not in full and "any_insp_prior" not in full
    assert "n_other_cat_0_250m" in fs.resolve_feature_set("full+other_food_context")
    assert not set(fs.LOCATION_GROUPS["census"]) & set(fs.resolve_feature_set("full-census"))
    loo = fs.ablation_sets("leave_one_out")
    assert set(loo) == {"baseline", "full"} | {f"full-{g}" for g in fs.FULL_GROUPS}
    with pytest.raises(ValueError):
        fs.resolve_feature_set("full+nope")
