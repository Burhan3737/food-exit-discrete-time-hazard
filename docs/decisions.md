# Decisions

Every choice that shapes the dataset, where it came from, and what is still open.
Sources: the team feature sheet (`provenance/dataAnalysisFeatureTrackingSheet.xlsx`), the F0/F6-F8 brief
(`provenance/da-features-brief_F0_F6_F7_F8.md`, decisions D1-D8), the F9-F11 notebook
(`provenance/f9_f10_f11_notebook_README.md`) and the project plan (instructor feedback, Nov 2026).
Numbers are from the 2026-12-03 data snapshot.

## 1. Frozen design (do not change for better model results)

| # | Decision | Value | Source |
|---|---|---|---|
| 1 | Unit | One food business at one address; licences linked into businesses under E2 | Plan |
| 2 | Food categories | EATING OR DRINKING, EXPANDED EATING/DRINKING, TAKE-OUT OR RETAIL FOOD (+ old names). Mobile vending, hawkers, sidewalk/curb-lane cafes excluded | D2/D3, F1 |
| 3 | E2 linking (main exit) | Successor at the same building key issued from 30 days before to 180 days after the cancellation, with the same cleaned operating **or** client name (exact match) | D1 |
| 4 | Still open | Last cancellation within 180 days of the snapshot counts as still open | Brief section 3 |
| 5 | Exit year | `ceil((exit - opening - 6 months) / 1 year)`, minimum 1 (cancellations are recorded at the missed renewal) | Proposal |
| 6 | Openings | Businesses whose first licence was issued 2010-01-01 to 2019-12-31; licences of all years are used as history. *Plus the evaluation-only 2022-23 production cohort (A11), which changes no 2010-19 row.* | Brief section 2 |
| 7 | Split by opening year | train 2010-14, validate 2015, test 2016-17, unused 2018-19. *Plus `production` 2022-23 (A11), evaluation only* | Proposal |
| 8 | Label censor per split | train 2016-01-01, validate 2017-12-31, test 2019-12-31. Licence-year k counts only if its recording deadline (opening + k years + 6 months) plus the 180-day look-ahead is on or before the censor | Proposal + grade-6 fix |
| 9 | As-of rule | Only information dated before the opening; open on d = issued < d and (no cancel or cancel > d) | Sheet |
| 10 | Building key | Address Point **root** (`ADDRESS_POINT_ID_LINK`), so a mall with several street numbers is one building; text key when unmatched | D5 |
| 11 | Coordinates | EPSG:2952 for all distances; WGS84 lat/lon kept | Brief section 4 |
| 12 | Geocoding | exact -> ward tie-break -> number fix -> nearest house number (same parity, +-20, **same ward**) -> DineSafe coordinates | Brief section 8, ward rule added 2026-12-03 |
| 13 | Neighbourhoods | 140 model (the 2006/2011/2016 profiles use it) | F7, F9 |
| 14 | Census as of opening | Last Census Day before the opening (2006-05-16 / 2011-05-10 / 2016-05-10); 2016 land area for every year; income = bracket-interpolated median ranked within the census year | F9/F10 notebook |
| 15 | Stations | Archived GTFS 2017-07-26 (has Line 3) + 6 Spadina-extension stations from 2017-12-17; Line 3 stations until 2023-07-24 | F11 notebook |
| 16 | Chain flag | Same cleaned operating name at >= 5 other building keys with a food licence issued before the opening | Proposal round 3 |
| 17 | Operator history | Same cleaned client name: food licences issued before the opening and cancellations dated before it, other businesses only | Proposal round 4 |
| 18 | F6 counts | Kept raw in the CSV; log1p in the model | D6 |
| 19 | F8 DineSafe | Sensitivity only, never in the main model: DineSafe history is survivor-biased (name-level match 14.3% of licences cancelled within 2 years vs 61.8% of active ones) | D7 |
| 20 | Excluded features | BIAs (current boundaries only), OpenStreetMap (incomplete history), neighbours' exits (built from the outcome) | Plan |

## 2. Decisions taken while assembling this repository (confirm with the team)

| # | Decision | Why | Easy to change? |
|---|---|---|---|
| A1 | **F4 "same category" = same F1 food type** as the opening (eating/drinking vs take-out/retail). The sheet's "EATING ESTABLISHMENT" and "RETAIL STORE (FOOD)" are the old names of these two types | Matches the proposal's same- vs other-category design; `n_retail_food_0_250m` keeps the sheet's literal version | Yes |
| A2 | F4 counts **distinct businesses**, each placed in the ring of its nearest licence; businesses F6 already counts are excluded | No double counting between rings or with F6 | Yes |
| A3 | Model uses the F4 **densities per km²** (all three rings), not raw counts | Rings of different area become comparable (proposal round 2) | `feature_sets.py` |
| A4 | **F5 is built but not in `full`**: it is the toggle group `other_food_context` | The sheet marks F5 "Needs decision" | `feature_set="full+other_food_context"` |
| A5 | **Pedestrian volume (TMC) is not built** | It is in the project guide but not on the team's feature sheet | Would need a new script |
| A6 | F2 chain count includes other-address licences issued before the opening even if they had closed by then | The rule says "licensed ... before the opening" | Yes, in `f2_operator_history.py` |
| A7 | F2 operator counts are licences, not businesses | As in the proposal wording | Yes |
| A8 | E1 = cancellation of the business's first licence; E3 = E2 exit where no food licence at all followed at the address. An E2 exit that is not an E3 exit is censored at that year | Gives every definition a complete person-period table | `build_dataset.py` |
| A9 | Loader defaults: `max_k=4`, season reference Winter, `opening_year_c` not z-scored, `n_same_type_same_addr` left out (nested in `n_food_same_addr`) | Train has 1 person-year at k = 5; stable references; per-year coefficient | `model_data.py`, `feature_sets.py` |
| A10 | F7 takes the municipality from the nearest Address Point within **100 m** (was 50 m) when the opening has no Address Point | The 40 DineSafe-fallback points sit up to ~75 m from an Address Point and were left without `is_core` | `NEAREST_POINT_M` in `f7_region.py` |
| A11 | **Production cohort (added 2026-12-05 at the user's request):** businesses opened 2022-01-01 to 2023-12-31 get features and labels like every other opening, `split = "production"`, censor date = the data snapshot (same 180-day look-ahead), and person-period rows. They are used **only** to score the frozen model on current data (the proposal's original transfer test, H4). Never trained on, never used for a modelling choice. 2020-21 (COVID) are not built. Their census values come from 2016, the last census on the 140-neighbourhood model (2021 uses the 158 model), so they are older than for the test cohort | Shows how the model does on today's businesses without touching the frozen 2010-19 design: rebuilt files are identical for every 2010-19 row (checked cell by cell) | `PROD_FROM/PROD_TO` in `f0_openings.py`, `PRODUCTION` in `build_dataset.py` |

## 2b. Modelling decisions (chosen on the validate split only; test untouched until frozen)

Keep rule, fixed before any result: keep a change if validate C-index (1st renewal) rises by at least 0.005
with Brier not worse, or Brier falls with C-index not lower by more than 0.002. Disclosure: when the rule was
applied, Brier falls below 0.0002 (about half a luck-only difference on validate) were treated as no change;
this decided C3 (cap, -0.00004) and C5 (interaction, -0.00013), both with C-index changes under 0.001, and was
settled before the test set was scored. Every change is applied the
same way to baseline and full. Full story with numbers: `notebooks/01_eda_and_model_skeleton.ipynb`, Parts 10-11.

| # | Decision | Validate evidence (Full, 1st renewal; Version 1: C 0.5933, Brier 0.16432, predicted 23.2% vs observed 21.2%) | Code |
|---|---|---|---|
| M1 | **Drop `opening_year_c`** (the opening-year trend) | The trend was learned on 2010-13 openings and stretched forward; without it C 0.5934 (same), Brier 0.16402 (better), predicted 22.2% (closer to 21.2%) | `version_spec(2)` |
| M2 | **Let every continuous fact bend**: add its z-score squared | C 0.6023 (+0.009), Brier 0.16359 (better); train AIC also better. Biggest bend: food businesses in the same building | `version_spec(2)`, `extra={"squares": ...}` |
| M3 | F5 stays out of `full` (answers O5) | C 0.5885 (-0.005) | - |
| M4 | No cap on food-court counts (answers O7) | Cap at 20: C +0.0006, no real change; log1p already tames the tail | - |
| M5 | Keep renter share (answers O6) | Dropping it: C -0.0016, Brier worse; VIFs all < 3.2 | - |
| M6 | No sit-down x competition interaction | C -0.0003 | - |
| M7 | Gradient-boosted trees: benchmark only | Same facts: C 0.5912, no better than the GLM, so the model's shape is not the limit | `BoostedHazard` |

**Version 2 (frozen 2026-12-05) = Version 1 + M1 + M2.** Validate: baseline C 0.5774, full C 0.6024; full vs
Version 1 full: +0.009 C (bootstrap 95% CI -0.004 to +0.022), Brier -0.0010 (CI -0.0017 to -0.0002).

**Test and production results (scored once, after freezing; notebook Parts 12-15, `results/tables/`):**

| | Baseline C | Full C | Full - baseline (bootstrap 95% CI) | Verdict |
|---|---|---|---|---|
| Version 1, test, 1st renewal | 0.580 | 0.604 | +0.024 (+0.005 to +0.045) | H1 met |
| Version 2, test, 1st renewal | 0.581 | 0.598 | +0.017 (-0.003 to +0.039) | best calibrated (Brier 0.1556); M2's gain did not repeat |
| Version 1, production 2022-23 | 0.543 | 0.555 | +0.011 (-0.008 to +0.032) | weaker; drift (first-year closing 22% -> 17%) |
| Version 2, production 2022-23 | 0.544 | 0.546 | +0.002 (-0.018 to +0.024) | location gain not beyond luck |

Neither version is changed after these results.

## 3. Open decisions for the team

| # | Question | Current state | Recommendation |
|---|---|---|---|
| O1 | **Validation horizon.** With censor 2017-12-31 the 2015 cohort resolves only the 1st renewal (k = 1); the test set has k = 2 for 2016 openings | 1st renewal only | Move `CENSOR["validate"]` to **2018-12-31** in `build_dataset.py` if you want IBS / 2nd-renewal metrics on validation too |
| O2 | **2014 openings in train.** 1,761 of the 1,771 eligible 2014 openings (every one from 2014-01-06 on) have no resolved licence-year under the 2016-01-01 censor | They contribute no rows | Say "train = openings of 2010-2013" in the report (grade-6 minor item 1) |
| O3 | Manual audit of E2 (the gate: ~200 cases, Cohen's kappa) | Not done in this repo | Do it before reporting E2 as "business exit" |
| O4 | Census rule: Census Day vs release date | Census Day | `CENSUS_ASOF` in `f9_f10_census.py` |
| O5 | F5 in the model? | Toggle only | **Answered (M3): stays out** |
| O6 | Collinearity: density vs renter share Spearman 0.69, income vs renter share -0.62 | All three in `census` | **Answered (M5): VIFs < 3.2, keep all three** |
| O7 | F6 food courts: raw count has a long tail (max 69) | log1p in the model | **Answered (M4): keep log1p, no cap** |

## 4. Known data issues

- 65 openings have no coordinates (unmatched addresses such as `966 & 972 DANFORTH AVE`); they stay in
  `openings.csv` and are not model-eligible (55 of them in the model splits).
- Cancel dates lag real closures by about two months, so a few counted neighbours had already closed.
- Chain and operator-history rates rise for later cohorts (more earlier history to look back on);
  `opening_year_c` absorbs the trend.
- Opening counts are business-level (17,920), lower than the proposal's licence-level 24,559, because
  licences of one business are merged under E2.
