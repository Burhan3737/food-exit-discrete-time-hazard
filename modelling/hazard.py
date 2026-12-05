"""The yearly exit-risk model: fit, read, predict, score, compare.

A discrete-time hazard model: a binomial GLM with a complementary log-log link, fitted on one row per
business per licence-year (person_period_*.csv via model_data.load_model_data). Every function takes
`md`, the object load_model_data() returns, so the train-only scaling is always the one in `md`.

    import sys; sys.path[:0] = ["data_prep", "modelling"]
    from model_data import load_model_data
    import hazard as hz
    md = load_model_data("e2", "full")
    res = hz.fit_hazard_model(md)
    hz.hazard_ratio_table(res)
    hz.evaluate(md, res, "validate", horizons=(1,))

Evaluation at horizon h (the h-th renewal) uses only businesses that could be watched through year h
(k_observed >= h). Their status at h is fully known, so no selection by outcome: a business that is only
"known" at h because it already closed would otherwise over-count closures.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

import feature_sets as fs
from model_data import load_model_data

SEED = 610
LINKS = {"cloglog": sm.families.links.CLogLog, "logit": sm.families.links.Logit}


# ---- 0. The two frozen versions -----------------------------------------------------------------------
def version_spec(version: int, feature_set="full") -> tuple[list[str], dict | None]:
    """(features, extra) for load_model_data. Version 1 = the design as proposed. Version 2 = the frozen
    improved model (decisions M1-M2, chosen on validate only, 2026-12-05): no opening-year trend, and every
    continuous fact may bend (its z-score squared is added). Applied the same way to baseline and full."""
    feats = fs.resolve_feature_set(feature_set)
    if version == 1:
        return feats, None
    if version == 2:
        feats = [c for c in feats if c != "opening_year_c"]
        return feats, {"squares": [c for c in feats if fs.TRANSFORMS[c]["scale"]]}
    raise ValueError("version must be 1 or 2")


def load_version(version: int, feature_set="full", definition: str = "e2"):
    feats, extra = version_spec(version, feature_set)
    return load_model_data(definition, feats, extra=extra)


# ---- 1. Fit ---------------------------------------------------------------------------------------
def fit_hazard_model(md, link: str = "cloglog"):
    """Fit on the train rows; standard errors clustered by neighbourhood. Raises if it does not converge."""
    family = sm.families.Binomial(link=LINKS[link]())
    res = sm.GLM(md.train.y, md.train.X, family=family).fit(
        cov_type="cluster", cov_kwds={"groups": md.train.groups})
    if not res.converged:
        raise RuntimeError(f"model did not converge ({md.feature_set}, {md.definition})")
    return res


# ---- 2. Read ---------------------------------------------------------------------------------------
def hazard_ratio_table(res) -> pd.DataFrame:
    """exp(beta) per feature with its 95% CI and p-value (year dummies k_* left out).
    Continuous features are z-scored, so their ratio is per 1 standard deviation (train)."""
    ci = res.conf_int()
    out = pd.DataFrame({"hazard_ratio": np.exp(res.params), "ci_low": np.exp(ci[0]),
                        "ci_high": np.exp(ci[1]), "p_value": res.pvalues})
    out = out[~out.index.str.startswith(fs.K_PREFIX)]
    unit = {c: ("per 1 SD" if fs.TRANSFORMS.get(c, {}).get("scale") else "yes vs no") for c in out.index}
    unit.update({c: "bend (per SD squared)" for c in out.index if c.endswith("^2")})
    unit.update({c: "together (product)" for c in out.index if "*" in c})
    unit["opening_year_c"] = "per year"
    for s in ("Spring", "Summer", "Fall"):
        unit[f"opening_season_{s}"] = "vs Winter"
    out.insert(0, "unit", pd.Series(unit))
    return out


def yearly_rates(md, res) -> pd.DataFrame:
    """Observed vs predicted exit rate per licence-year on the train rows (sanity check)."""
    d = pd.DataFrame({"k": md.train.ids["k"].to_numpy(), "observed": md.train.y.to_numpy(),
                      "predicted": res.predict(md.train.X).to_numpy()})
    return d.groupby("k").agg(rows=("observed", "size"), observed=("observed", "mean"),
                              predicted=("predicted", "mean"))


# ---- 3. Predict ------------------------------------------------------------------------------------
def predict_exit_by(md, res, split: str, h: int) -> np.ndarray:
    """P(exit by the h-th renewal) per business of `split`, in the order of md[split].openings.
    = 1 - product over k = 1..h of (1 - yearly exit chance)."""
    X = md.horizon_X(split, h)
    p = pd.Series(np.asarray(res.predict(X)), index=X.index)
    survive = (1 - p).groupby(level=[0, 1], sort=False).prod()
    ops = md[split].openings
    key = pd.MultiIndex.from_frame(ops[["licence_no", "opening_date"]])
    return 1 - survive.reindex(key).to_numpy()


# ---- 4. Score --------------------------------------------------------------------------------------
def eval_frame(md, res, split: str, h: int) -> pd.DataFrame:
    """Businesses watchable through year h, with predicted risk, observed exit by h and time cut at h."""
    ops = md[split].openings.assign(risk=predict_exit_by(md, res, split, h))
    f = ops[ops["k_observed"] >= h].reset_index(drop=True)
    f["closed"] = f[f"exit_by_h{h}"].astype(int)
    f["time_h"] = np.minimum(f["time"], h)
    return f


def cindex(closed, time, risk, tied_tol: float = 1e-8) -> float:
    """Harrell's C-index, the same pairs and tie rules as sksurv.metrics.concordance_index_censored,
    vectorised per event time (the bootstrap calls it thousands of times). A pair (i, j) counts when
    i closed at time t and j was still open after t (or censored at t); concordant if risk_i > risk_j,
    half a point if the risks tie."""
    closed, time, risk = np.asarray(closed, bool), np.asarray(time), np.asarray(risk, float)
    conc = ties = pairs = 0.0
    for t in np.unique(time[closed]):
        ev = risk[closed & (time == t)]
        rs = np.sort(risk[(time > t) | ((time == t) & ~closed)])
        lo = np.searchsorted(rs, ev - tied_tol, "left")
        hi = np.searchsorted(rs, ev + tied_tol, "right")
        conc += lo.sum(); ties += (hi - lo).sum(); pairs += len(rs) * len(ev)
    if pairs == 0:
        raise ValueError("no comparable pairs")
    return float((conc + 0.5 * ties) / pairs)


def score(f: pd.DataFrame) -> dict:
    """C-index (ranking), Brier score (accuracy) and the observed vs mean predicted exit rate."""
    c = cindex(f["closed"].to_numpy(), f["time_h"].to_numpy(), f["risk"].to_numpy())
    return {"n": len(f), "cindex": float(c), "brier": float(((f["risk"] - f["closed"]) ** 2).mean()),
            "observed_rate": float(f["closed"].mean()), "predicted_rate": float(f["risk"].mean())}


def evaluate(md, res, split: str, horizons=(1, 2)) -> pd.DataFrame:
    return pd.DataFrame([{"h": h, **score(eval_frame(md, res, split, h))} for h in horizons]).set_index("h")


def calibration_table(f: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """Mean predicted vs observed exit rate by decile of predicted risk."""
    g = pd.qcut(f["risk"].rank(method="first"), bins, labels=False)
    return f.groupby(g).agg(n=("closed", "size"), predicted=("risk", "mean"), observed=("closed", "mean"))


# ---- 5. Compare: paired bootstrap over businesses ---------------------------------------------------
def paired_bootstrap(md_a, res_a, md_b, res_b, split: str = "test", horizons=(1, 2), n_boot: int = 1000,
                     seed: int = SEED, mask=None) -> pd.DataFrame:
    """B minus A for C-index and Brier, resampling BUSINESSES with replacement (same sample for both).
    mask: optional function frame -> boolean array to score a subgroup (e.g. core only).
    Returns point difference, 95% percentile CI, and the share of resamples where B is better."""
    rng = np.random.default_rng(seed)
    rows = []
    for h in horizons:
        fa, fb = eval_frame(md_a, res_a, split, h), eval_frame(md_b, res_b, split, h)
        if not (fa["licence_no"].to_numpy() == fb["licence_no"].to_numpy()).all():
            raise ValueError("the two models are not scored on the same businesses")
        if mask is not None:
            keep = np.asarray(mask(fa))
            fa, fb = fa[keep].reset_index(drop=True), fb[keep].reset_index(drop=True)
        sa, sb = score(fa), score(fb)
        diffs = []
        for _ in range(n_boot):
            i = rng.integers(0, len(fa), len(fa))
            a, b = score(fa.iloc[i]), score(fb.iloc[i])
            diffs.append((b["cindex"] - a["cindex"], b["brier"] - a["brier"]))
        d = np.array(diffs)
        for j, m in enumerate(["cindex", "brier"]):
            better = (d[:, j] > 0) if m == "cindex" else (d[:, j] < 0)
            rows.append({"h": h, "metric": m, "n": sa["n"], "A": sa[m], "B": sb[m], "B_minus_A": sb[m] - sa[m],
                         "ci_low": np.percentile(d[:, j], 2.5), "ci_high": np.percentile(d[:, j], 97.5),
                         "share_B_better": better.mean()})
    return pd.DataFrame(rows)


# ---- 6. Feature-set experiments ----------------------------------------------------------------------
def run_feature_sets(sets: dict, definition: str = "e2", split: str = "validate", horizons=(1,),
                     link: str = "cloglog") -> pd.DataFrame:
    """Fit and score each named feature set (e.g. feature_sets.ablation_sets('add_one'))."""
    rows = []
    for name, cols in sets.items():
        m = load_model_data(definition, cols)
        r = fit_hazard_model(m, link)
        for h, s in evaluate(m, r, split, horizons).iterrows():
            rows.append({"model": name, "h": h, "n_features": len(m.features), **s.to_dict(),
                         "aic": r.aic})
    return pd.DataFrame(rows)


# ---- 6b. Benchmark: a flexible model on the same rows ------------------------------------------------
class BoostedHazard:
    """Gradient-boosted trees on the same person-period rows and design matrix, predicting the yearly
    exit chance. A benchmark only: if this flexible model cannot rank businesses much better than the
    GLM, the limit is in the information we have, not in the shape of the model. Its settings are
    fixed up front (not tuned on validate); early stopping uses a slice of TRAIN only."""

    def __init__(self, seed: int = SEED, **kw):
        from sklearn.ensemble import HistGradientBoostingClassifier
        params = dict(learning_rate=0.05, max_iter=500, max_leaf_nodes=15, min_samples_leaf=100,
                      l2_regularization=1.0, early_stopping=True, validation_fraction=0.2,
                      n_iter_no_change=30, random_state=seed)
        self.model = HistGradientBoostingClassifier(**{**params, **kw})
        self.converged = True

    def fit(self, md):
        self.columns = list(md.train.X.columns)
        self.model.fit(md.train.X.to_numpy(), md.train.y.to_numpy())
        return self

    def predict(self, X):
        return self.model.predict_proba(X[self.columns].to_numpy())[:, 1]


# ---- 7. Failure analysis --------------------------------------------------------------------------
def failure_table(md, res, split: str = "test", h: int = 1) -> pd.DataFrame:
    """Per neighbourhood: businesses, observed and predicted exit rate, and error = observed - predicted."""
    f = eval_frame(md, res, split, h)
    t = f.groupby(fs.CLUSTER).agg(n=("closed", "size"), observed=("closed", "mean"), predicted=("risk", "mean"))
    t["error"] = t["observed"] - t["predicted"]
    return t.reset_index()


def morans_i(values: np.ndarray, W: np.ndarray, n_perm: int = 999, seed: int = SEED) -> tuple[float, float]:
    """Moran's I of `values` with a 0/1 neighbour matrix W (row-standardised here) and a permutation p-value."""
    x = np.asarray(values, float) - np.mean(values)
    Wr = W / np.maximum(W.sum(axis=1, keepdims=True), 1)

    def stat(v):
        return len(v) / Wr.sum() * (v @ Wr @ v) / (v @ v)

    obs = stat(x)
    rng = np.random.default_rng(seed)
    perm = np.array([stat(rng.permutation(x)) for _ in range(n_perm)])
    return float(obs), float((np.sum(perm >= obs) + 1) / (n_perm + 1))
