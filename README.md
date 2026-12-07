# Food-business exit prediction with a discrete-time hazard model (spatial survival analysis of Toronto licences)

**Does location shape restaurant survival in Toronto?** This repository turns City of Toronto open data
(business licences, address points, neighbourhood census profiles, TTC stations, DineSafe) into a
model-ready dataset for a discrete-time survival model of food-business exit.

- **Unit:** one food business at one address, opened 2010-01-01 to 2019-12-31 (17,920 openings).
- **Outcome:** exit under rule E2 (licence cancelled and not renewed by the same business at that address
  within 180 days). E1 and E3 are sensitivity definitions.
- **Model the dataset is built for:** one yearly exit-risk model (binomial GLM, complementary log-log link,
  one row per business per licence-year), fitted twice. The *baseline* fit uses business details only and
  the *full* fit adds location. The gap between them answers the research question.

---

## 1. Setup (once, about 5 minutes)

Requirements: **Python 3.12** and about 1 GB of disk space for the raw data.

| | Windows (PowerShell) | macOS / Linux |
|---|---|---|
| 1. Get the code | `git clone <repo-url>` then `cd food-exit-discrete-time-hazard` | same |
| 2. Create the environment | `powershell -ExecutionPolicy Bypass -File setup.ps1` | `bash setup.sh` |
| 3. Check it | `.\.venv\Scripts\python.exe -m pytest -q tests` | `.venv/bin/python -m pytest -q tests` |

The setup scripts create `.venv/` and install the pinned packages in `requirements.txt`.
Before the data is built, tests that need outputs are skipped and the rest pass.

> **Windows long paths:** if `pip` fails with "No such file or directory" on a very long path, move the repo
> to a short folder (e.g. `C:\dev\`) or enable long paths in Windows. Jupyter Lab is deliberately not in
> `requirements.txt` for this reason; open notebooks in VS Code (the `ipykernel` it needs is installed).

From here on, `python` means the environment's interpreter: `.\.venv\Scripts\python.exe` on Windows,
`.venv/bin/python` on macOS/Linux (or activate the venv first).

## 2. Build the dataset (one command, about 6 minutes plus download time)

```bash
python run_pipeline.py
```

This runs every step in order and stops at the first failure:

| # | Step | Script | Output (`data/features/`) |
|---|---|---|---|
| 1 | Download raw data (skips files already present) | `data_prep/download.py` | `data/raw/`, `data/manifest.json` |
| 2 | **F0** Openings: geocode, link licences into businesses, exits, split | `f0_openings.py` | `f0_openings.csv`, `f0_licences.csv` |
| 3 | **F1** Food category (mobile vendors removed) | `f1_category.py` | `f1_category.csv` |
| 4 | **F2** Chain flag, operator's earlier licences and cancellations | `f2_operator_history.py` | `f2_operator_history.csv` |
| 5 | **F3** Opening season, month, year trend | `f3_opening_time.py` | `f3_opening_time.csv` |
| 6 | **F6** Food businesses in the same building | `f6_same_address.py` | `f6_same_address.csv` |
| 7 | **F7** Former municipality, 140-model neighbourhood | `f7_region.py` | `f7_region.csv` |
| 8 | **F8** DineSafe inspections before opening (sensitivity only) | `f8_dinesafe.py` | `f8_dinesafe.csv` |
| 9 | **F4/F5** Same-category rings (0-100/100-250/250-500 m); other-category within 250 m | `f4_f5_neighbours.py` | `f4_same_category.csv`, `f5_other_category.csv` |
| 10 | **F9/F10** Population density, income rank, renter share (last census) | `f9_f10_census.py` | `f9_f10_census.csv` |
| 11 | **F11** Distance to the nearest *open* subway/RT station | `f11_station.py` | `f11_station.csv` |
| 12 | Assemble the final tables | `build_dataset.py` | `data/final/*`, `docs/data_dictionary.md` |

Every step also writes a `<step>_report.txt` (row counts, match rates, distributions, checks) next to its
output. Read them; they are the evidence for the report.

Useful options:

```bash
python run_pipeline.py --list              # show the steps
python run_pipeline.py --skip-download     # raw data already present
python run_pipeline.py --from f4_f5_neighbours   # re-run from a step onwards
python run_pipeline.py --only build_dataset      # re-run one step
python data_prep/download.py --force       # re-download everything (new snapshot)
```

Then run the tests again; with outputs present they also check the real data (as-of rules, row counts):
`python -m pytest -q tests` (79 tests).

## 3. What you get (`data/final/`, git-ignored)

| File | One row per | Use |
|---|---|---|
| `openings.csv` | opening (17,920; all splits incl. `unused` 2018-19) | Description, EDA, maps, evaluation by horizon |
| `person_period_e2.csv` | eligible business x observed licence-year (**main**) | Model fitting |
| `person_period_e1.csv`, `person_period_e3.csv` | same, under exit rules E1 / E3 | Sensitivity analysis |
| `dataset_report.txt` | - | Counts, events, hazard by year, missing values, 7 sanity checks |

Every column is described in **[`docs/data_dictionary.md`](docs/data_dictionary.md)** (generated from
`data_prep/feature_sets.py`).
What each feature means, how it was built, and how it lands in the training CSVs, in plain words: **[`docs/features.md`](docs/features.md)**.
The same as a printable team guide with data-source and code links, plus next steps:
**[`docs/guide/feature_guide.pdf`](docs/guide/feature_guide.pdf)** (rebuild with `python docs/guide/build_guide.py`; needs pandoc and Microsoft Edge).
What to do next, from the dataset to the report (model choice, transformations, experiments, dates):
**[`docs/guide/modelling_roadmap.pdf`](docs/guide/modelling_roadmap.pdf)**.
**The whole analysis, start to finish, in plain English: [`notebooks/01_eda_and_model_skeleton.ipynb`](notebooks/01_eda_and_model_skeleton.ipynb)**: data exploration, then the modelling journey (Version 1 as planned, practice scores, weak spots, improvements tried one at a time on validate, the final test taken once, bootstrap, experiments, the 2022-23 production test, failure map, limitations). Run All takes about 3 minutes; every table and chart is also saved to `results/`. Open it in VS Code with the `.venv` kernel, or in JupyterLab (on Windows from a `subst` drive, because long paths are off).

**Results in one line:** adding location facts improves the ranking of who closes by the 1st renewal by +0.024 C-index on the 2016-17 test set (Version 1, bootstrap 95% CI +0.005 to +0.045), mainly through same-type competition within 100 m; on 2022-23 openings the model is weaker (C about 0.55) because closing rates and several links changed. Details and limitations: notebook Parts 12-18 and `docs/decisions.md` §2b.

Main dataset (E2, snapshot 2026-12-03):

| Split | Openings | Businesses with rows | Person-years | Exits | Horizons observed |
|---|---|---|---|---|---|
| train (2010-14) | 9,272 | 7,469 | 15,501 | 2,877 | k = 1-4 (label censor 2016-01-01) |
| validate (2015) | 1,766 | 1,763 | 1,766 | 375 | k = 1 (censor 2017-12-31) |
| test (2016-17) | 3,491 | 3,481 | 4,815 | 869 | 2016 to k = 2, 2017 to k = 1 (censor 2019-12-31) |
| unused (2018-19) | 3,391 | 0 | 0 | 0 | outcomes run into COVID |
| production (2022-23) | 3,947 | 3,941 | 8,323 | 1,384 | evaluation only (decision A11); censor = snapshot |

## 4. Start training

```python
import sys; sys.path.insert(0, "data_prep")
import statsmodels.api as sm
from model_data import load_model_data

d = load_model_data(definition="e2", feature_set="baseline")   # or "full"
fam = sm.families.Binomial(link=sm.families.links.CLogLog())
m = sm.GLM(d.train.y, d.train.X.astype(float), family=fam).fit(
        cov_type="cluster", cov_kwds={"groups": d.train.groups})
print(m.summary())                      # exp(coef) = hazard ratio per licence-year
p_test = m.predict(d.test.X.astype(float))
```

What the loader does for you (`data_prep/model_data.py`):
- returns `d.train`, `d.validate`, `d.test`, each with `.X` (design matrix), `.y` (event), `.groups`
  (`nbhd140_id`, for clustered standard errors) and `.ids`;
- builds licence-year dummies `k_1..k_4` (baseline hazard, no intercept) and one-hot `opening_season`
  (reference Winter);
- applies log1p to counts and densities and **fits z-scores on train rows only**, then applies them to
  validate and test (no leakage);
- uses the same openings for every feature set by default (`sample="full"`), so baseline vs full is a
  matched comparison;
- caps at `max_k=4` by default (train has a single person-year at k = 5).

Feature sets are named, and can be combined for the ablations:

```python
load_model_data(feature_set="full")                    # baseline + all location groups
load_model_data(feature_set="baseline+transit")        # add one group
load_model_data(feature_set="full-census")             # leave one group out
load_model_data(feature_set="full+other_food_context") # F5, if the team keeps it
load_model_data(definition="e1")                       # sensitivity: another exit rule
d.test.openings        # one row per opening: time, event, known_h1/exit_by_h1, known_h2/exit_by_h2
d.horizon_X("test", 2)  # design rows k = 1..2 per opening, to predict survival to the 2nd renewal
```

Location groups: `competition` (F4), `same_building` (F6), `region` (F7 `is_core`), `census` (F9/F10),
`transit` (F11). `other_food_context` (F5) is a toggle and `dinesafe_history` (F8) is sensitivity-only;
neither is in `full`.

## 5. Repository layout

```
food-exit-discrete-time-hazard/
├── README.md                 this file
├── CLAUDE.md                 context for Claude Code sessions in this repo
├── requirements.txt          pinned packages (Python 3.12)
├── setup.ps1 / setup.sh      environment setup
├── run_pipeline.py           runs every step in order
├── data_prep/
│   ├── common.py             paths, seed, name/address cleaning, geocoder, DineSafe loader
│   ├── download.py           City of Toronto CKAN downloads + manifest
│   ├── f0_openings.py ... f11_station.py   one script per feature
│   ├── feature_sets.py       feature groups, transforms, column docs (single source of truth)
│   ├── build_dataset.py      final tables + data dictionary
│   └── model_data.py         loader for modelling (train-only transforms, optional caps/squares/interactions)
├── modelling/
│   └── hazard.py             fit, hazard ratios, predictions, C-index/Brier, calibration, bootstrap,
│                             frozen Versions 1-2, boosting benchmark, failure table, Moran's I
├── tests/                    pytest, one file per feature + build/loader
├── notebooks/
│   └── 01_eda_and_model_skeleton.ipynb   the whole analysis: exploration + modelling journey (Steps 1-10)
├── presentation/
│   └── cp610_food_exit_presentation.pptx (+ .pdf)   21-slide class presentation (5 sections, speaker notes)
├── results/
│   ├── tables/               every results table from the notebook (CSV, committed)
│   └── figures/              every results chart from the notebook (PNG, committed)
├── data/
│   ├── manifest.json         every raw file: URL, SHA-256, download date, SNAPSHOT_DATE (committed)
│   ├── reference/            ttc_station_dates.csv, built by hand from the TTC page (committed)
│   ├── raw/                  downloads (git-ignored)
│   ├── features/             per-feature outputs and reports (git-ignored)
│   └── final/                model-ready tables (git-ignored)
└── docs/
    ├── decisions.md          every design decision, its source, and what is still open
    ├── data_dictionary.md    every column (generated)
    ├── features.md           plain-language guide: each feature, and the CSVs the model trains on
    ├── guide/                feature_guide.pdf (team guide with links), modelling_roadmap.pdf (next steps)
    │                         + their source .md, CSS and build_guide.py
    └── provenance/           the team's feature sheet, the F0/F6-F8 brief, the F9-F11 notebook (archival)
```

## 6. Rules every change must keep

1. **As-of rule:** a feature may use only information dated before the opening date. A licence is open on
   date d if `issued < d` and (`cancel_date` is blank or `cancel_date > d`). Each feature has a test for it.
2. **Temporal split by opening year**, never random. Labels are censored per split (see `docs/decisions.md`).
3. **Transforms are fitted on train only.**
4. **No raw data and no owner names are ever committed.** Client names are used for matching only and never
   written out.
5. **Fixed seed 610; EPSG:2952 (metres) for every distance.**
6. The E2 settings (window -30/+180 days, exact match on cleaned names) are frozen: never tune them for
   better model results.

## 7. Data sources

All City of Toronto datasets are under the Open Government Licence - Toronto. Exact files, URLs and SHA-256
hashes are in `data/manifest.json`.

| Dataset | Used for |
|---|---|
| [Business Licences and Permits](https://open.toronto.ca/dataset/municipal-licensing-and-standards-business-licences-and-permits/) | Openings, exits, business attributes, neighbour counts |
| [Address Points](https://open.toronto.ca/dataset/address-points-municipal-toronto-one-address-repository/) | Geocoding, former municipality, building grouping |
| [Neighbourhoods (140 model)](https://open.toronto.ca/dataset/neighbourhoods/) | Neighbourhood of each opening |
| [Neighbourhood Profiles 2006/2011/2016](https://open.toronto.ca/dataset/neighbourhood-profiles/) | Density, income, renter share |
| [TTC GTFS](https://open.toronto.ca/dataset/ttc-routes-and-schedules/) (current + 2017-07-26 archive) | Station locations |
| TTC Official Opening Dates page -> `data/reference/ttc_station_dates.csv` | Which stations were open when |
| [DineSafe](https://open.toronto.ca/dataset/dinesafe/) (current + 2001-2023) | Geocoding fallback; F8 sensitivity feature |
