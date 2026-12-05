---
title: "Modelling Roadmap"
subtitle: "From the dataset we have to the final report: which transformations, which model, and in what order"
date: "4 December 2026 · report due Thursday 17 December 2026 · CP610 team project"
---

# The short answer {.newpage}

::: note
**Model: a discrete-time hazard model, i.e. a logistic-type regression (binomial GLM with a
*complementary log-log* link) fitted on one row per business per licence-year.** Fit it twice: Baseline
(business details) and Full (business + location). Not linear regression, not a decision tree as the
main model.

**Transformations: already built** into the loader: year dummies, one-hot season, log(1 + x) for skewed
counts, z-scores fitted on train only. Two checks remain (correlation, food-court outliers). No
resampling, no PCA, no imputation.
:::

This is not a new choice. It is the design the instructor asked for after the proposal (one interpretable
model, fitted twice as a matched comparison) and it is written into
the team's project guide (Step 8, in the course folder) and the repo's [`docs/decisions.md`][decisions]. This
roadmap explains **why** it is the right model, and lays out every step from here to the report.

## Where we are today

| Stage | State |
|---|---|
| Raw data downloaded, F0-F11 features, training CSVs | **Done** (`python run_pipeline.py`, 79 tests pass) |
| Transformations (loader `model_data.py`) | **Done** |
| Baseline and Full fits | **Run once, both converge** (checked 4 Dec). No results saved yet |
| Exploration charts (spec requirement) | **To do** (or collect what the team already has) |
| Manual check of the exit rule (the "gate") | **Not done**: the project guide says never cut it |
| Evaluation, experiments, failure analysis | **To do** |
| Report (IEEE, ≤ 10 pages) | **To do** |

```
 DATA (done)          TRANSFORM (done)        MODEL (next)            EVALUATE              REPORT
 openings.csv   ->    model_data.py     ->    cloglog GLM       ->    C-index, Brier,  ->   IEEE LaTeX
 person_period        logs, z-scores,         Baseline + Full         calibration,          Dec 17
 _e2.csv              dummies                 (statsmodels)           bootstrap, ablation
```

# Step 1: Why this model and not another {.newpage}

## What our data looks like

- One row per business per licence-year (`person_period_e2.csv`). The target `event` is **0/1**: did it
  close **in this year**?
- Many businesses are **still open** when we stop watching (censored). We know they survived *at least*
  that long, not when they will close.
- Closures are recorded **once a year**, at the renewal. Time is in whole years, not days.
- About **19% of business-years end in an exit** (train: 2,877 of 15,500). Not a rare event.

Any model we choose must handle a binary yearly outcome, censoring and yearly time.

## The options, compared

| Model | Fits our problem? | Why |
|-----|------------|------------------------|
| **Linear regression** | No | The target is 0/1, not a quantity. A straight line predicts "probabilities" below 0 or above 1, and the errors are not normal. Using "years survived" as the target instead throws away the still-open businesses or treats them as if they closed. |
| **Logistic classifier "closed within 2 years?"** | No (as the main model) | Every still-open business that was not watched for 2 full years has no label: it must be dropped or wrongly counted as survived. Validation (2015 openings) has only 1 year of data, so it could not be used. |
| **Decision tree / random forest / gradient boosting** | Optional extra only | Can capture non-linear effects and interactions, but there is no single coefficient per feature, so "does location matter and how much" needs SHAP or similar. The instructor dropped the forest/SHAP part and asked for one interpretable model. |
| **Cox proportional-hazards model** | Possible, but a worse fit | Built for exact event times. Ours come in yearly lumps (thousands of exits on the same renewal), which Cox handles poorly (ties). |
| **Discrete-time hazard model (cloglog GLM)** | **Yes: our model** | Uses every business, including still-open ones, for exactly the years we saw them. Built for yearly time. Gives one coefficient per feature, read as a **hazard ratio** ("1.08× the yearly exit risk"). Standard, interpretable, fast. |

## How the chosen model works, in plain words

For each business and each licence-year *k*, the model predicts **the chance it closes in that year,
given it was still open at the start of it**:

$$ P(\text{exit in year } k \mid \text{open at start}) = 1 - \exp\!\big(-\exp(\alpha_k + \beta_1 x_1 + \dots + \beta_p x_p)\big) $$

- $\alpha_k$: one number per year (the columns `k_1`...`k_4`): the typical risk in year 1, year 2, ...
  (risk is highest in year 1: 22% in train, then about 15%).
- $\beta$: one coefficient per feature. $e^{\beta}$ is the **hazard ratio**: how many times higher the
  yearly exit risk is per one-unit change (per 1 standard deviation for scaled features).
- The *cloglog* link (the double exponential) is the one that matches an underlying continuous risk
  observed once a year, which is why it is used instead of the plain logistic (*logit*) link. The logit
  link is a one-line robustness check.

**Survival to the h-th renewal** is the product of "did not close" over the years:
$S(h) = \prod_{k=1}^{h} (1 - p_k)$. The C-index and Brier score are computed from it.

**Standard errors** are clustered by neighbourhood (`nbhd140_id`), because businesses in the same
neighbourhood are not independent.

# Step 2: The transformations (done, and why)

All of these happen inside [`model_data.py`][modeldata] when it builds `X`. The CSVs keep raw values.

| # | Transformation | Applied to | Why |
|-|----------|---------------|----------------------|
| 1 | **One row per business per year** (person-period) | Every eligible opening | Turns survival into a yearly 0/1 problem and handles censoring: a still-open business just has no `event` = 1 row |
| 2 | **Year dummies** `k_1`...`k_4`, no intercept | `k` | Lets each licence-year have its own base risk, with no assumed shape |
| 3 | **Left as 0/1** | `is_eating`, `is_chain`, `operator_has_prior_cancel`, `shared_addr`, `is_core` | Already on a natural scale |
| 4 | **One-hot, Winter as reference** | `opening_season` | Categories need one column each; a fixed reference keeps coefficients comparable across runs |
| 5 | **log(1 + x)** | Counts and densities: operator licences, F4 densities, `n_food_same_addr`, `pop_density` | Long right tails (food courts up to 69); the log stops a few extreme values from dominating, and "doubling" becomes the unit of change. `+1` handles zeros |
| 6 | **z-score** (mean 0, SD 1) | All continuous features | Coefficients become "per 1 SD", so features can be compared |
| 7 | **Fitted on train only** | Means and SDs of step 6 | Validate and test must not influence anything the model learns (leakage rule) |
| 8 | **Same rows for Baseline and Full** | Missing-value filter | The comparison must use the same businesses; today nothing is missing |

## What we deliberately do not do

| Technique | Why not |
|---|---|
| Oversampling, SMOTE, class weights | Exits are 19% of business-years, not rare. Resampling changes the predicted probabilities, which breaks the Brier score and calibration, two of our three metrics |
| PCA or other feature compression | Kills interpretability: we need one coefficient per named feature to say *which* location aspect matters |
| Imputation | No missing values in any model column |
| Scaling or encoding fitted on all the data | Leakage (step 7) |

## Two checks still to do

1. **Correlated census features (open decision O6).** Already checked on 4 Dec: every variance
   inflation factor (VIF) in the Full train matrix is **below 3.2** (renter share 3.19, density 3.17,
   `is_core` 3.17). The usual concern starts at 5-10, so **keep all three** and close O6.
2. **Food-court outliers (O7).** After log(1 + x), check the largest residuals and the
   `n_food_same_addr` coefficient with and without capping at, say, 20. If the result barely moves, keep
   the log and close O7.

Optional, if time: plot the observed exit rate by decile of each continuous feature to check that a
straight line in the (logged, scaled) feature is a fair shape.

# Step 3: The roadmap, day by day {.newpage}

Thirteen days are left. The order below puts the things the report cannot do without first.

### Phase A · 4-6 Dec · Start the gate and fit the models

::: card
**A1. Start the manual check of the exit rule (O3), in parallel, all three of us.** The project guide
calls it the gate and says never to cut it.

- Draw 200 E2 exits from 2012-17 openings (seed 610). Give each person a list: operating name, address,
  opening and exit dates. **No owner names.**
- Label each from Street View history, archived websites and reviews: continued, ownership change,
  relocated, replaced, closed, unclear. Two people label the same 60 to measure agreement (Cohen's kappa).
- Result decides the wording: E2 correct ≥ 80% → "business exit"; otherwise "licence turnover".

**A2. Fit the three models on train** (one script, results saved to a file):

| Fit | Features | Purpose |
|---|---|---|
| Year-only | `k_1`...`k_4` only | Floor: a model that knows nothing about the business |
| **Baseline** | + business details (8 columns) | The spec's baseline |
| **Full** | + location (10 columns) | The main method |

```python
import sys; sys.path.insert(0, "data_prep")
import statsmodels.api as sm
from model_data import load_model_data
fam = sm.families.Binomial(link=sm.families.links.CLogLog())
fits = {}
for name in ([], "baseline", "full"):                # [] = year-only
    md = load_model_data("e2", name)
    fits[str(name)] = sm.GLM(md.train.y, md.train.X, family=fam).fit(
        cov_type="cluster", cov_kwds={"groups": md.train.groups})
```

**A3. Hazard-ratio table** for Full: $e^{\beta}$ with 95% CI for every feature. This is the main
"urban insight" table of the report.
:::

### Phase B · 6-8 Dec · Evaluate

::: card
**B1. Metrics at the 1st and 2nd renewal**, from `md.test.openings` and `md.horizon_X("test", h)`:

- **C-index**: does the model rank who closes first correctly? (0.5 = coin toss)
- **Brier score**: squared gap between predicted probability and what happened (lower is better).
- **Calibration**: predicted vs observed exit rate by decile of predicted risk (one plot).

Add `scikit-survival` (or `lifelines`) to `requirements.txt` for the C-index; the Brier score at a
horizon is a few lines of NumPy on businesses whose status is known (`known_h1`, `exit_by_h1`).

**B2. Validate first, test once.** Use validate (1st renewal only, see O1) to catch mistakes. Then score
the test set **once** and do not change the model after seeing it.

**B3. Is Full really better?** Paired bootstrap: resample **businesses** (`business_id`) 1,000 times,
recompute C-index and Brier for both models on the same sample, report the difference with a 95% CI.
Proposal's pre-stated bar (H1): ΔC ≥ 0.01 with the CI above 0; a CI wider than ±0.01 means
"inconclusive", not "no effect".
:::

### Phase C · 8-10 Dec · Experiments (spec: controlled experiment + robustness)

::: card
| Experiment | How | Answers |
|---|---|---|
| **Ablation, add one** | Baseline + each location group alone: `feature_sets.ablation_sets("add_one")` | Which location group carries the signal |
| **Ablation, leave one out** | Full minus each group: `ablation_sets("leave_one_out")` | Does a group add anything the others don't |
| **Distance effect (H2)** | In the Full fit, compare the HR of `dens_same_cat_0_100m` vs `_100_250m` | Does nearby competition hurt and wider clustering help? Bar: HR ≥ 1.05 vs ≤ 0.95 |
| **Exit definition** | Refit with `load_model_data("e1", ...)` and `("e3", ...)` | Do conclusions survive a different exit rule? |
| **Robustness** | Fit/evaluate separately for core vs suburbs, eating vs take-out | Does location matter differently by area or business type? |
| **Toggles** | `"full+other_food_context"` (F5, decides O5); `"full+dinesafe_history"` (F8) | Sensitivity only |
| **Link function** | Same Full fit with the logit link | Results should barely move |
:::

### Phase D · 10-11 Dec · Failure analysis

::: card
- For each test business: observed exit by the 2nd renewal minus predicted probability.
- Average by neighbourhood (`nbhd140_id`) and map it (neighbourhood polygons from D3).
- Do errors cluster? (Moran's I, optional.) Look at the 3-5 worst neighbourhoods and say what the model
  misses (construction, plazas, rent, chains).
:::

### Phase E · 11-17 Dec · Report and code

::: card
- **11-15 Dec:** write the IEEE report (≤ 10 pages): introduction and feedback, related work, data and
  outcome check, exploration, method, experimental design, results, urban insight, failures and
  limitations, conclusion. Every claim must point to one experiment above.
- **Exploration charts** (spec requirement), if not already made: exit-rate map core vs suburbs, survival
  curves by category and area, renewal spikes, survival under E1/E2/E3.
- **16 Dec:** rerun everything from a fresh clone; README lists data links, seed 610 and versions.
- **17 Dec:** submit.
:::

### Optional, only if everything above is done

A gradient-boosting classifier (e.g. scikit-learn `HistGradientBoostingClassifier`) on the **same
person-period rows** (with `k` as a feature) predicts the same yearly exit chance with non-linear effects.
Compare its test C-index with Full. It answers one question: *would a flexible model find much more
location signal?* It is a side note, never the main result.

# Step 4: Decisions to settle now {.newpage}

| # | Decision | Recommendation |
|--|---------------|------------------------|
| O1 | Validation sees only the 1st renewal | Accept it: use validate as a check, report 2nd-renewal results on test (2016 openings) |
| O2 | 2014 openings give no train rows | Write "trained on 2010-2013 openings" in the report |
| O3 | Manual check of E2 | **Start 4 Dec** (Phase A1). It decides how we name the outcome |
| O4 | Census as of Census Day | Keep |
| O5 | F5 in the Full model? | Decide from the toggle experiment (Phase C); default: leave out |
| O6 | Correlated census features | **Close: keep all three** (all VIFs < 3.2, checked 4 Dec) |
| O7 | Food-court outliers | Check capping once (Step 2); keep log(1 + x) if results barely move |
| new | Pedestrian volume (in the project guide, not built) | Too late to build and test well: state it as a limitation |
| new | Where the code goes | `modelling/` scripts (fit, evaluate, experiments, maps) writing tables and figures to `results/` |

## What must not change

Frozen in [`docs/decisions.md`][decisions] §1: the E2 rule, the splits and censor dates, the
"as of the opening date" rule, F8 only as a sensitivity check, train-only scaling, and owner names never
in any output. Results are reported as they come out, including if location adds little.

## Links

- Feature guide (what every column is): [`docs/guide/feature_guide.pdf`][guide]
- Loader: [`data_prep/model_data.py`][modeldata] · Feature sets and ablations: [`data_prep/feature_sets.py`][fsets]
- Decisions: [`docs/decisions.md`][decisions]
- statsmodels GLM (binomial, cloglog link, clustered errors): <https://www.statsmodels.org/stable/glm.html>
- scikit-survival metrics (C-index, Brier): <https://scikit-survival.readthedocs.io/en/stable/api/metrics.html>
- Background reading, discrete-time survival: Singer & Willett, *Applied Longitudinal Data Analysis*
  (2003), chapters 10-12.

[decisions]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/docs/decisions.md
[modeldata]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/data_prep/model_data.py
[fsets]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/data_prep/feature_sets.py
[guide]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/docs/guide/feature_guide.pdf
