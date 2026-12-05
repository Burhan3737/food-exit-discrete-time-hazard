"""Loader for the modelling notebooks: person-period design matrices for the cloglog hazard
model, plus the opening-level frame for C-index / Brier evaluation by horizon.

    import sys; sys.path.insert(0, "data_prep")
    from model_data import load_model_data
    md = load_model_data("e2", "full")            # or "baseline", "full-census", ...
    md.train.X, md.train.y, md.train.groups       # design, event, nbhd140_id
    md.transformer                                # fitted on train rows only
    md.test.openings                              # one row per opening: time, event, horizons
    md.horizon_X("test", 2)                       # rows k = 1..2 per test opening, for S(2)

    import statsmodels.api as sm
    fam = sm.families.Binomial(link=sm.families.links.CLogLog())
    fit = sm.GLM(md.train.y, md.train.X, family=fam).fit(
        cov_type="cluster", cov_kwds={"groups": md.train.groups})

Design: one dummy per licence-year k (k_1, k_2, ...; no intercept, levels from train), then
the selected features transformed as in feature_sets.TRANSFORMS. Every fitted quantity
(z-score means/sds, optional median imputation) comes from the TRAIN rows only and is then
applied unchanged to validate and test (leakage rule).

Sample: by default rows with a missing value in any FULL feature are dropped from every
feature set, so baseline and full are fitted and evaluated on the same openings (the gap
between them is the research question). Pass sample=None to drop only on the selected columns.
"""
from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import feature_sets as fs  # noqa: E402
from build_dataset import EVAL_SPLITS, FINAL, spells  # noqa: E402

LOG = logging.getLogger("model_data")
HORIZONS = (1, 2)                 # 1st and 2nd renewal
_DTYPES = {"licence_no": str, "opening_date": str, "business_id": str, "split": str}


class DesignTransformer:
    """Raw feature columns -> design matrix. fit() on train rows only."""

    def __init__(self, features: list[str], impute: str | None = None, extra: dict | None = None):
        """extra (optional model changes, all off by default):
          caps:         {column: upper value}, applied to the raw value before log/scaling
          squares:      [column, ...] adds (z-score)^2 so the effect can bend (continuous columns)
          interactions: [(a, b), ...] adds the product of the two transformed columns"""
        if impute not in (None, "median"):
            raise ValueError("impute must be None or 'median'")
        self.features = list(features)
        self.impute = impute
        self.extra = {"caps": {}, "squares": [], "interactions": [], **(extra or {})}
        for c in list(self.extra["caps"]) + list(self.extra["squares"]) + [x for ab in self.extra["interactions"] for x in ab]:
            if c not in self.features:
                raise ValueError(f"extra term uses {c!r}, which is not in the feature set")
        self.k_levels: list[int] = []
        self.means: dict[str, float] = {}
        self.sds: dict[str, float] = {}
        self.medians: dict[str, float] = {}
        self.fitted = False
        self.columns_: list[str] = []

    # transforms that need no fitting
    def _apply_kind(self, df: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for c in self.features:
            kind = fs.TRANSFORMS[c]["kind"]
            v = df[c]
            if kind == "categorical":
                lv = fs.CATEGORICAL_LEVELS[c]
                bad = set(v.dropna().unique()) - set(lv)
                if bad:
                    raise ValueError(f"{c}: unknown levels {sorted(bad)}; expected {lv}")
                out[c] = v
                continue
            v = pd.to_numeric(v).astype(float)
            if c in self.extra["caps"]:
                v = v.clip(upper=self.extra["caps"][c])
            if kind in ("log1p", "log"):
                if (v < 0).any() or (kind == "log" and (v <= 0).any()):
                    raise ValueError(f"{c}: values out of range for {kind}")
                v = np.log1p(v) if kind == "log1p" else np.log(v)
            out[c] = v
        return pd.DataFrame(out, index=df.index)

    def _numeric(self):
        return [c for c in self.features if fs.TRANSFORMS[c]["kind"] != "categorical"]

    def fit(self, df: pd.DataFrame) -> "DesignTransformer":
        self.k_levels = sorted(int(k) for k in df["k"].unique())
        t = self._apply_kind(df)
        if self.impute == "median":
            self.medians = {c: float(t[c].median()) for c in self._numeric()}
            t = t.fillna(self.medians)
        for c in self._numeric():
            if fs.TRANSFORMS[c]["scale"]:
                m, s = float(t[c].mean()), float(t[c].std(ddof=0))
                if not np.isfinite(s) or s == 0:
                    LOG.warning("%s is constant on train; not scaled", c)
                    s = 1.0
                self.means[c], self.sds[c] = m, s
        self.fitted = True
        self.columns_ = list(self.transform(df.head(1)).columns)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted:
            raise RuntimeError("fit the transformer on the training rows first")
        unseen = sorted(set(int(k) for k in df["k"].unique()) - set(self.k_levels))
        if unseen:
            raise ValueError(f"licence-years {unseen} not seen in train (levels {self.k_levels}); use max_k")
        X = pd.DataFrame({f"{fs.K_PREFIX}{k}": (df["k"] == k).astype(float) for k in self.k_levels},
                         index=df.index)
        t = self._apply_kind(df)
        if self.impute == "median":
            t = t.fillna(self.medians)
        for c in self.features:
            if fs.TRANSFORMS[c]["kind"] == "categorical":
                for lv in fs.CATEGORICAL_LEVELS[c][1:]:            # first level = reference
                    X[f"{c}_{lv}"] = (t[c] == lv).astype(float).where(t[c].notna())
            elif c in self.means:
                X[c] = (t[c] - self.means[c]) / self.sds[c]
            else:
                X[c] = t[c]
        for c in self.extra["squares"]:
            X[f"{c}^2"] = X[c] ** 2
        for a, b in self.extra["interactions"]:
            X[f"{a}*{b}"] = X[a] * X[b]
        return X

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    @property
    def columns(self) -> list[str]:
        return list(self.columns_)


@dataclass
class SplitData:
    X: pd.DataFrame
    y: pd.Series
    groups: pd.Series
    ids: pd.DataFrame                 # licence_no, opening_date, business_id, k
    openings: pd.DataFrame            # one row per opening (evaluation frame)


@dataclass
class ModelData:
    definition: str
    feature_set: str
    features: list[str]
    transformer: DesignTransformer
    train: SplitData
    validate: SplitData
    test: SplitData
    dropped: dict = field(default_factory=dict)
    production: SplitData | None = None   # 2022-23 openings, evaluation only (decision A11)

    def __getitem__(self, split: str) -> SplitData:
        return getattr(self, split)

    def horizon_X(self, split: str, h: int) -> pd.DataFrame:
        """Design rows k = 1..h for every opening of the split (index: licence_no, opening_date, k).
        S(h) = prod over k of (1 - p_k); use with openings' known_h / exit_by_h columns."""
        rows = expand_horizon(self[split].openings, h)
        X = self.transformer.transform(rows)
        X.index = pd.MultiIndex.from_frame(rows[["licence_no", "opening_date", "k"]])
        return X


def expand_horizon(openings: pd.DataFrame, h: int) -> pd.DataFrame:
    rows = openings.loc[openings.index.repeat(h)].reset_index(drop=True)
    rows["k"] = np.tile(np.arange(1, h + 1), len(openings))
    return rows


def opening_frame(definition: str = "e2", max_k: int | None = None, final_dir: Path = FINAL,
                  openings: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per eligible opening with at least one observed licence-year:
    time = last observed licence-year, event = exit in that year; for each horizon h,
    known_h = status at h is known (exited by h, or observed through h) and exit_by_h.
    (For sksurv-style continuous times code censored spells at time + 0.5.)"""
    op = openings if openings is not None else pd.read_csv(final_dir / "openings.csv", dtype=_DTYPES,
                                                           low_memory=False)
    op = op[op["model_eligible"] == 1].reset_index(drop=True)
    sp = spells(op, definition, max_k)
    op = op.assign(time=sp["last_k"].to_numpy(), event=sp["event"].to_numpy())
    op = op[op["time"] >= 1].reset_index(drop=True)
    for h in HORIZONS:
        op[f"exit_by_h{h}"] = ((op["event"] == 1) & (op["time"] <= h)).astype(int)
        op[f"known_h{h}"] = ((op["exit_by_h" + str(h)] == 1) | (op["time"] >= h)).astype(int)
    cols = (["licence_no", "opening_date", "business_id", "split", "time", "event", "k_observed"]
            + [f"{p}{h}" for h in HORIZONS for p in ("known_h", "exit_by_h")]
            + [c for c in fs.ALL_MODEL_COLUMNS if c in op.columns] + [fs.CLUSTER])
    return op[cols]


def load_model_data(definition: str = "e2", feature_set: str | list[str] = "full",
                    max_k: int | None = 4, sample: str | list[str] | None = "full",
                    impute: str | None = None, final_dir: Path = FINAL, extra: dict | None = None) -> ModelData:
    """definition: 'e2' (main), 'e1', 'e3'. feature_set: see feature_sets.resolve_feature_set.
    max_k: drop licence-years above max_k (administrative censoring at max_k). Default 4: train has
    a single person-year at k=5 (openings of 1-3 Jan 2010), which gives a degenerate k_5 dummy.
    sample: rows must be complete on these columns too (default: the FULL set), so every
    feature set uses the same openings. impute='median' fills instead of dropping (train medians).
    extra: optional model changes (caps, squares, interactions); see DesignTransformer."""
    if definition not in ("e1", "e2", "e3"):
        raise ValueError("definition must be 'e1', 'e2' or 'e3'")
    feats = fs.resolve_feature_set(feature_set)
    need = list(dict.fromkeys(feats + (fs.resolve_feature_set(sample) if sample else [])))
    pp = pd.read_csv(final_dir / f"person_period_{definition}.csv", dtype=_DTYPES, low_memory=False)
    absent = [c for c in need + [fs.CLUSTER] if c not in pp.columns]
    if absent:
        files = sorted({f for f, (_, cols) in fs.FEATURE_FILES.items() for c in absent if c in cols})
        raise KeyError(f"columns {absent} not in person_period_{definition}.csv; build with {files}")
    if max_k is not None:
        pp = pp[pp["k"] <= max_k]
    ops = opening_frame(definition, max_k, final_dir)

    check = [fs.CLUSTER] + (need if impute is None else [])
    ok_pp = pp[check].notna().all(axis=1)
    ok_op = ops[check].notna().all(axis=1)
    dropped = {}
    for s in EVAL_SPLITS:
        m = pp["split"] == s
        dropped[s] = {"rows": int((m & ~ok_pp).sum()), "openings": int(((ops["split"] == s) & ~ok_op).sum()),
                      "events": int(pp.loc[m & ~ok_pp, "event"].sum())}
        lvl = logging.WARNING if dropped[s]["rows"] else logging.INFO
        LOG.log(lvl, "%s/%s: dropped %d person-years (%d openings, %d events) with missing values",
                definition, s, dropped[s]["rows"], dropped[s]["openings"], dropped[s]["events"])
    pp, ops = pp[ok_pp], ops[ok_op]

    tr = DesignTransformer(feats, impute=impute, extra=extra).fit(pp[pp["split"] == "train"])
    parts = {}
    for s in EVAL_SPLITS:
        d = pp[pp["split"] == s].reset_index(drop=True)
        parts[s] = SplitData(X=tr.transform(d), y=d["event"].astype(int), groups=d[fs.CLUSTER].astype(int),
                             ids=d[["licence_no", "opening_date", "business_id", "k"]],
                             openings=ops[ops["split"] == s].reset_index(drop=True))
    name = feature_set if isinstance(feature_set, str) else "custom"
    return ModelData(definition, name, feats, tr, parts["train"], parts["validate"], parts["test"], dropped,
                     production=parts.get("production"))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for fset in ("baseline", "full"):
        md = load_model_data("e2", fset)
        print(f"\n{fset}: features {md.features}")
        for s in EVAL_SPLITS:
            p = md[s]
            print(f"  {s}: X {p.X.shape}, events {int(p.y.sum())}, openings {len(p.openings)}")
        print("  design columns:", list(md.train.X.columns))
