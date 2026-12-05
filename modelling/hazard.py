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
from sksurv.metrics import concordance_index_censored

import feature_sets as fs
from model_data import load_model_data

SEED = 610
LINKS = {"cloglog": sm.families.links.CLogLog, "logit": sm.families.links.Logit}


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


def score(f: pd.DataFrame) -> dict:
    """C-index (ranking), Brier score (accuracy) and the observed vs mean predicted exit rate."""
    c = concordance_index_censored(f["closed"].astype(bool).to_numpy(), f["time_h"].to_numpy(),
                                   f["risk"].to_numpy())[0]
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
