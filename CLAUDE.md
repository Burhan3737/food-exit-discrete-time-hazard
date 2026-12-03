# CLAUDE.md: food-exit-discrete-time-hazard (discrete-time cloglog hazard model of Toronto food-business exit)

CP610 Data Analysis (Master of Applied Computing, Fall 2026) team project, Urban Computing track.
**Question:** do historically reliable location features improve prediction of when a Toronto food
business exits, compared with business details alone? One discrete-time hazard model (binomial GLM,
cloglog link, person-period rows) fitted twice: baseline (business only) vs full (business + location).

Read first: `README.md` (setup, pipeline, outputs, how to train), `docs/decisions.md` (frozen design, choices
taken, open questions), `docs/data_dictionary.md` (every column).

## State (2026-12-03)

- The dataset pipeline is complete: `python run_pipeline.py` builds F0-F11 and `data/final/` from raw data
  in about 6 minutes; 79 tests pass. Main table `person_period_e2.csv`: 22,082 person-years, 4,121 exits.
- `data_prep/model_data.py::load_model_data()` gives train/validate/test design matrices with train-only
  transforms. Baseline and full cloglog fits converge.
- **Next:** model fitting and evaluation (C-index and Brier by 1st/2nd renewal, calibration, paired bootstrap
  over businesses, ablation by location group, E1/E3 sensitivity, core vs suburbs, failure maps), then the
  IEEE report (due Dec 17, 2026). Open team decisions are in `docs/decisions.md` section 3.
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
- Course rule: the CP610 outline says AI is not permitted for completing course projects without
  instructor permission. Remind the user once per task.
- Scratch work goes in `.agentTempWork/` (git-ignored). No AI attribution in code, commits or documents.

## Commands

```bash
python run_pipeline.py [--skip-download] [--from STEP | --only STEP] [--list]
python -m pytest -q tests
python data_prep/model_data.py        # loader smoke test: prints baseline/full shapes
```
(`python` = `.venv\Scripts\python.exe` on Windows, `.venv/bin/python` elsewhere.)
