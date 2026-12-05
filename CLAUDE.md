# CLAUDE.md: food-exit-discrete-time-hazard (discrete-time cloglog hazard model of Toronto food-business exit)

CP610 Data Analysis (Master of Applied Computing, Fall 2026) team project, Urban Computing track.
**Question:** do historically reliable location features improve prediction of when a Toronto food
business exits, compared with business details alone? One discrete-time hazard model (binomial GLM,
cloglog link, person-period rows) fitted twice: baseline (business only) vs full (business + location).

Read first: `README.md` (setup, pipeline, outputs, how to train), `docs/decisions.md` (frozen design, choices
taken, open questions), `docs/data_dictionary.md` (every column).

## CURRENT GOAL (set by the user 2026-12-05; keep working until it is met)

**Defendable results, in ONE plain-English notebook: `notebooks/01_eda_and_model_skeleton.ipynb`.** It reads
as a journey anyone can follow: where we started, what each step showed, what we changed to improve and why,
and where we ended. No second notebook. Every explanation in simple plain English.

Steps (each one a notebook section; commit + push after each):
1. Version 1 as designed: fill in the 7 skeleton jobs (code in `modelling/hazard.py`), train Baseline + Full,
   run the six correctness checks.
2. Practice-set (validate) scores for Version 1.
3. Diagnose weaknesses (calibration, curved effects, open choices O5 F5 toggle, O7 food-court cap).
4. Improve one change at a time, judged on VALIDATE ONLY; for each: what changed (data or model), why,
   validate result, kept or dropped. Record every kept change in `docs/decisions.md`.
5. Final exam (test) ONCE, for Version 1 and the improved version.
6. Paired bootstrap over businesses: is Full better than Baseline beyond luck?
7. Experiments: ablation by location group, H2 near vs far competition, E1/E3, core vs suburbs, eating vs take-out.
8. Production test: frozen model on 2022-23 openings (`split == "production"`, decision A11).
9. Failure map + spatial clustering of errors.
10. Limitations: only real ones, each with evidence (e.g. accuracy ceiling from missing rent/sales data).

Rules for this goal: never tune on test or production; never change the frozen design for better scores;
a limitation is stated only with the evidence that it is real; commit + push at each defined step (user
request 2026-12-05; raw/generated data never committed); remind once per task of the CP610 AI policy.

## State (2026-12-05)

- The dataset pipeline is complete: `python run_pipeline.py` builds F0-F11 and `data/final/` from raw data
  in about 6 minutes; 86 tests pass. Main table `person_period_e2.csv`: 22,082 person-years, 4,121 exits in
  train/validate/test, plus the evaluation-only **production** cohort (2022-23 openings, decision A11):
  3,941 businesses, 8,323 person-years, 1,384 exits. Adding it left every 2010-2019 row identical (checked).
- `data_prep/model_data.py::load_model_data()` gives train/validate/test/production design matrices with
  train-only transforms. `modelling/hazard.py`: fit, hazard ratios, predictions, C-index/Brier, calibration,
  paired bootstrap, feature-set runs, failure table, Moran's I (tests in `tests/test_modelling.py`).
- **Goal status (2026-12-05): met.** The notebook runs end to end (Steps 1-10 + summary, ~3 min); results in
  `results/` and `docs/decisions.md` §2b (M1-M7, test/production table). Version 2 is frozen; nothing may be
  changed because of test or production results. Remaining: E2 hand audit (O3), the IEEE report.
- The wider project notes (proposal, plan, grading history) live outside this repo in the course folder
  `CP-610_Data_Analysis/project/context.md`.

## Rules

- **As-of rule** for every feature: only information dated before the opening date. Every feature script
  has a test that proves it.
- **Never regress the frozen design** in `docs/decisions.md` section 1 (E2 window and name matching, split,
  label censors, chain/operator history counted only before the opening, F8 sensitivity-only). If a request
  conflicts with it, say so before changing anything.
- Transforms and scaling are fitted on train only (`model_data.py`).
- **Privacy:** client (owner) names are used for matching only. Never write them to outputs, reports, logs
  or commits.
- Raw data and generated data (`data/raw`, `data/features`, `data/final`) are never committed;
  `data/manifest.json` and `data/reference/` are.
- New feature: one script `data_prep/fN_*.py` -> `data/features/fN_*.csv` (one row per F0 opening, keyed
  `licence_no` + `opening_date`) + a report + `tests/test_fN.py`; register its columns in
  `data_prep/feature_sets.py` (`FEATURE_FILES`, `COLUMN_DOCS`, `TRANSFORMS`, a group) and add the step
  to `run_pipeline.py`.
- Seed 610. EPSG:2952 for distances.
- Scratch work goes in `.agentTempWork/` (git-ignored). No AI attribution in code, commits or documents.

## Commands

```bash
python run_pipeline.py [--skip-download] [--from STEP | --only STEP] [--list]
python -m pytest -q tests
python data_prep/model_data.py        # loader smoke test: prints baseline/full shapes
# Jupyter (Windows long paths are off): subst J: "<repo path>", then from J:\  .venv\Scripts\jupyter-lab.exe
```
(`python` = `.venv\Scripts\python.exe` on Windows, `.venv/bin/python` elsewhere.)
