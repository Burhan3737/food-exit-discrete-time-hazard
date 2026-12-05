# Features: what each one is and how it was made

A plain-language guide to F0-F11. For the exact column definitions, types and units see
[`data_dictionary.md`](data_dictionary.md); for why each design choice was made see
[`decisions.md`](decisions.md). Numbers are from the 2026-12-03 data snapshot and come from the
reports each script writes to `data/features/fN_report.txt`.

## At a glance

| # | Feature | In plain words | Model use | Script |
|---|---|---|---|---|
| F0 | Openings table | Every food business opened 2010-2019, with its location and whether/when it exited | Base of everything (rows, keys, labels) | `f0_openings.py` |
| F1 | Food type | Sit-down eating/drinking vs take-out/retail | Baseline | `f1_category.py` |
| F2 | Chain and operator history | Is it a chain? Has the owner run other food businesses, and did any close? | Baseline | `f2_operator_history.py` |
| F3 | Opening time | Season and year of opening | Baseline | `f3_opening_time.py` |
| F4 | Same-type competition | How many similar food businesses are open nearby, in 3 distance rings | Full (competition) | `f4_f5_neighbours.py` |
| F5 | Other-type food context | How many food businesses of the *other* type are within 250 m | Toggle only (not in full) | `f4_f5_neighbours.py` |
| F6 | Same building | How many other food businesses share the building (plazas, food courts) | Full (same_building) | `f6_same_address.py` |
| F7 | Region | Downtown core vs suburbs, and which of the 140 neighbourhoods | Full (region) + cluster id | `f7_region.py` |
| F8 | DineSafe history | Was the building inspected as a food premises before the opening? | Sensitivity only | `f8_dinesafe.py` |
| F9 | Population density | People per km² in the neighbourhood | Full (census) | `f9_f10_census.py` |
| F10 | Income and renters | Neighbourhood income rank and share of renting households | Full (census) | `f9_f10_census.py` |
| F11 | Transit access | Distance to the nearest subway/RT station open at the time | Full (transit) | `f11_station.py` |

**Baseline** model = business details only (F1-F3). **Full** model = baseline + location (F4, F6, F7, F9,
F10, F11). The difference between the two answers the research question.

Which CSV each feature ends up in, under which column name, and how it is transformed before training:
see [The CSVs the model is trained on](#the-csvs-the-model-is-trained-on) at the end.

## The one rule every feature follows: "as of the opening date"

Each feature describes the business **on the day it opened** (call it *d*), using only information dated
**before** *d*. Nothing from the future leaks in.

- A neighbouring licence counts as "open on *d*" only if it was **issued before *d*** and was **not
  cancelled** (or cancelled after *d*).
- Census values come from the last census taken **before** *d*.
- A subway station counts only if it was **carrying passengers on *d***.
- Every feature that depends on dates has a test that checks this (in `tests/test_fN.py`).

## Shared building blocks (`common.py`)

These are used by several features, so they are explained once here.

**Data sources** (all City of Toronto open data unless noted; downloaded by `download.py`, file hashes in
`data/manifest.json`):

| Source | Used by |
|---|---|
| Municipal business licences | F0-F6 |
| Address Points (every street address with coordinates) | F0, F6, F7 |
| 140 social-planning neighbourhoods (polygons) | F7 |
| DineSafe food-inspection records, 2001-present | F0 (geocoding fallback), F8 |
| Neighbourhood Profiles, censuses 2006 / 2011 / 2016 | F9, F10 |
| TTC GTFS schedule feeds (archived 2017-07-26 + current) | F11 |
| `data/reference/ttc_station_dates.csv` (hand-built from TTC opening-date pages) | F11 |

**Cleaning names and addresses.**
- Names: upper-case, strip accents, `&` becomes `AND`, punctuation removed, legal words dropped
  (`INC`, `LTD`, `CORP`, ...). Example: `Café Roma Inc.` becomes `CAFE ROMA`.
- Addresses: unit numbers, postal codes and punctuation removed; street types and directions
  standardised to the Address Points style. Example: `123 Queen Street West, Unit 2` becomes
  `123 QUEEN ST W`.

**Geocoding (address to coordinates).** Each cleaned licence address is matched to an Address Point,
trying these steps in order and stopping at the first that works:
1. **Exact** address match (if the address exists in several wards, the licence's ward breaks the tie).
2. **Number fix**: simplify the house number (`325B` to `325`, `1060-62` to `1060`) and try again.
3. **Nearest number**: closest house number on the same street, same side (odd/even), within ±20,
   in the same ward.
4. **DineSafe**: use the coordinates DineSafe gives for the same address.

Result: 94.3% of openings matched exactly, 99.6% got coordinates; 65 openings stay unmatched.
All distances are measured in metres in EPSG:2952 (a flat map projection for Toronto).

**Building key.** Malls often have one building but several street numbers. Address Points links these
to one "root" point, so the building key is that root id. Every licence in the same mall therefore
shares one building key. Unmatched addresses get a text key from the address.

---

## F0: Openings table (the base)

**What it is.** One row per food business that opened between 2010-01-01 and 2019-12-31, with its
location, its train/validate/test split, and whether and when it exited. Every other feature is one row
per F0 opening, joined on `licence_no` + `opening_date`.

**How it was made.**
1. Keep fixed-location food licences: *Eating or Drinking Establishment*, *Expanded Eating/Drinking*,
   *Take-out or Retail Food*. Mobile vending (food trucks, carts) and patio permits are excluded.
   Drop bad rows (cancel before issue, future dates, outside Toronto). 63,515 food licences remain.
2. Clean and geocode every licence (see above) and give it a building key.
3. **Link licences into businesses (rule E2).** The City sometimes cancels a licence and issues a new one
   to what is really the same business. So a cancelled licence is linked to a new
   licence at the **same building**, issued **30 days before to 180 days after** the cancellation, with
   the **same cleaned operating name or owner name**. Linked licences form one business.
4. The business's **opening date** = issue date of its first licence. Keep businesses opened 2010-2019:
   **17,920 openings** (10,489 eating/drinking, 7,431 take-out/retail).
5. **Exit (E2):** every licence of the business is cancelled, and the last cancellation is at least
   180 days before the snapshot (otherwise it may still be renewed, so it counts as still open).
   76.1% of openings had exited by the snapshot.
6. **Exit year:** licences are cancelled at the missed yearly renewal, so
   `exit_year = ceil((exit date - opening date - 6 months) / 1 year)`, minimum 1.
7. **Split by opening year:** train 2010-14, validate 2015, test 2016-17, unused 2018-19.

**Sensitivity exit rules.** E1 = the first licence was cancelled (ignores the linking). E3 = E2 exit
**and** no food licence of any kind was issued at that building around the closing (the address "goes
dark").

**Privacy.** Owner names are used only for linking in step 3; they are never written to any output.

Tests: `tests/test_f0.py` (linking window, name matching, still-open rule, exit year, split).

## F1: Food type

**What it measures.** Whether the business is a sit-down **eating/drinking** place or a **take-out/retail**
food shop. These are different business models with different costs and customers.

**How it was made.** The category of the business's first (opening) licence is mapped to
`EATING_DRINKING` or `TAKEOUT_RETAIL`. `is_eating` = 1 for eating/drinking.

**Key numbers.** 58.5% eating/drinking. The share falls from about 64% (2010-11) to about 55% (2016-19).

**In the model.** `is_eating` (baseline). Test: `tests/test_f1.py`.

## F2: Chain and operator history

**What it measures.** Two kinds of experience behind the new business:
- **Chain:** is the business's name already licensed at many other locations?
- **Operator history:** has the same owner run other food businesses before, and has any of them closed?

**How it was made.**
- **Chain.** Count the distinct *other* buildings where the same cleaned operating name held a food
  licence issued before *d* (`n_chain_other_addr`). `is_chain` = 1 if that count is **5 or more**.
- **Operator history.** Find food licences of *other* businesses held by the same cleaned owner
  (client) name, issued before *d*: `n_operator_prior_licences`. Of those, count the ones cancelled
  before *d*; `operator_has_prior_cancel` = 1 if any.
- Empty names never match anything.

**Key numbers.** 11.6% of openings are chains (255 distinct chain names). 22.2% have an owner with prior
food licences; 14.5% have an owner with a prior cancellation. 35.5% of owners are numbered Ontario
companies, which limits how well owner names match. Both rates rise for later cohorts because there is
more history to look back on; the opening-year trend (F3) absorbs this.

**In the model.** `is_chain`, `n_operator_prior_licences` (log1p, z-scored), `operator_has_prior_cancel`
(baseline). Test: `tests/test_f2.py`.

## F3: Opening time

**What it measures.** When in the year, and in which year, the business opened. Season controls for
openings timed around busy periods; year controls for changes over time (economy, rules, data coverage).

**How it was made.** From the opening date: month, season (Dec-Feb Winter, Mar-May Spring, Jun-Aug
Summer, Sep-Nov Fall) and year. `opening_year_c` = year - 2010, a simple linear trend.

**Key numbers.** Openings are spread fairly evenly: Winter 4,029, Spring 4,934, Summer 4,534, Fall 4,423.

**In the model.** `opening_season` (one-hot, Winter is the reference), `opening_year_c` (baseline).
Test: `tests/test_f3.py`.

## F4: Same-type competition nearby

**What it measures.** How many food businesses **of the same type** (from F1) were already open around
the new business on its opening day. This is the direct competition.

**How it was made.**
1. Take every food licence open on *d* (issued before *d*, not yet cancelled).
2. Measure straight-line distance from the opening to each one.
3. Count **distinct businesses** (not licences) in three non-overlapping rings: **0-100 m**, **100-250 m**,
   **250-500 m**. A business with several licences nearby is counted once, in the ring of its nearest one.
4. Exclude the business itself and everything in its own building (those are counted by F6), so nothing
   is counted twice.
5. Divide each count by the ring's area (0.031, 0.165 and 0.589 km²) to get **density per km²**, so rings
   of different size are comparable.

**Key numbers.** Median counts: 3 within 100 m, 7 at 100-250 m, 13 at 250-500 m. Downtown is far
denser: within 100 m the core averages 7.8 same-type businesses vs 1.8 in the suburbs.

**In the model.** `dens_same_cat_0_100m`, `dens_same_cat_100_250m`, `dens_same_cat_250_500m` (log1p,
z-scored; full, group *competition*). Test: `tests/test_f4_f5.py`.

## F5: Other-type food context nearby

**What it measures.** How many food businesses **of the other type** are within 250 m: for a restaurant,
the nearby take-out/retail shops; for a take-out shop, the nearby restaurants. It describes how much of a
"food area" the location is, rather than direct competition.

**How it was made.** Same method and rules as F4, one ring (0-250 m), other food type. A second column,
`n_retail_food_0_250m`, counts take-out/retail businesses whatever the opening's type (the team sheet's
original wording); it is kept for reference only.

**Key numbers.** Median 10 other-type businesses within 250 m; core 24.0 on average vs 6.1 in the suburbs.

**In the model.** `n_other_cat_0_250m` is built but **not** in the full model; the team has not yet
decided whether to use it (`decisions.md` A4, O5). It can be switched on with
`feature_set="full+other_food_context"`. Test: `tests/test_f4_f5.py`.

## F6: Food businesses in the same building

**What it measures.** How many other food businesses were already open **in the same building** on the
opening day. A business in a food court or plaza lives in a very different setting from a standalone shop.

**How it was made.** Using the building key (one key per mall, see above), count the other businesses
with a food licence open on *d* in that building. `shared_addr` = 1 if there is at least one.
`n_same_type_same_addr` counts only the same food type (descriptive).

**Key numbers.** 53.0% of openings share their building with at least one other food business. Median 1,
but a long tail: food courts such as 300 Borough Dr (Scarborough Town Centre) and 1 Dundas St W reach
66-69.

**In the model.** `n_food_same_addr` (log1p, z-scored), `shared_addr` (full, group *same_building*).
Test: `tests/test_f6.py`.

## F7: Region (core vs suburbs, neighbourhood)

**What it measures.** Where in the city the business is: the **former municipality** (before the 1998
amalgamation: Toronto, East York, Etobicoke, North York, Scarborough, York) and which of the **140
neighbourhoods** it falls in.

**How it was made.**
1. Former municipality: taken from the matched Address Point. If the opening has coordinates but no
   Address Point, the nearest Address Point within 100 m is used.
2. Neighbourhood: point-in-polygon on the 140 neighbourhood boundaries; if a point falls just outside
   every polygon, the nearest polygon within 100 m.
3. `is_core` = 1 if the former municipality is the old City of Toronto.

**Key numbers.** 52.0% of openings are in the core. Every one of the 140 neighbourhoods has openings
(5 to 1,033 each).

**In the model.** `is_core` (full, group *region*). `nbhd140_id` is used to cluster the standard errors
(businesses in one neighbourhood are not independent) and to join the census (F9/F10). The 140-model is
used because the 2006/2011/2016 census profiles are published on it. Test: `tests/test_f7.py`.

## F8: DineSafe inspection history (sensitivity only)

**What it measures.** Whether the building had already been inspected by DineSafe (Toronto's food-safety
program) before the opening, i.e. whether it was an established food premises.

**How it was made.**
1. Stack every DineSafe file (2001-present, about 339,000 inspections) and geocode the addresses the
   same way as the licences.
2. DineSafe has no licence number, so it is matched to the opening **by building key**, or by coordinates
   within 25 m when the DineSafe address did not match an Address Point.
3. Count inspections at the building in the 3 and 5 years before *d*; `any_insp_prior` = 1 if any
   inspection at all before *d*.

**Why it is not in the main model.** DineSafe history is **survivor-biased**: businesses that close
quickly are often never inspected (only 14.3% of licences cancelled within 2 years match DineSafe by
name, vs 61.8% of active ones). It also covers later years better (`any_insp_prior` rises from 30% of
2010 openings to 55% of 2019 openings). So it is used only in a sensitivity check.

**Key numbers.** 41.4% of openings have a prior inspection at their building. `dinesafe_matched` (building
appears in DineSafe at any date, 89.1%) uses future data and is a coverage flag only, never a model input.

**In the model.** `any_insp_prior`, sensitivity group *dinesafe_history* only. Test: `tests/test_f8.py`.

## F9: Population density

**What it measures.** How many people live in the business's neighbourhood per km², a proxy for local
customers within walking distance.

**How it was made.**
1. Pick the census in force at the opening: the last census whose Census Day is before *d*
   (2006-05-16, 2011-05-10 or 2016-05-10). So 2010 openings use 2006, 2012-15 use 2011, 2017-19 use 2016;
   2011 and 2016 openings are split at Census Day.
2. Take that census's population for the opening's neighbourhood (from F7).
3. Divide by the neighbourhood's land area. The **2016** land area is used for every year, because the
   boundaries did not change and three 2006 area values are wrong.

**Checks.** Neighbourhood populations add up to the City total (2011 and 2016 exactly, 2006 within 0.07%).

**Key numbers.** Median 6,144 people/km² (range 921 to 44,321).

**In the model.** `pop_density` (log1p, z-scored; full, group *census*). Tests:
`tests/test_f9_f10_f11.py`.

## F10: Neighbourhood income and renter share

**What it measures.** How well-off the neighbourhood is, and how much of it rents, from the same census as
F9.

**How it was made.**
- **Income.** The census gives household counts per income bracket, not the median itself. The median
  household income is estimated by finding the bracket that holds the middle household and interpolating
  linearly inside it. The 140 neighbourhoods are then **ranked within that census year** (1 = poorest,
  140 = richest) and `income_pctile` = rank / 140. Ranking (rather than dollars) removes inflation and the
  different bracket sets of each census.
- **Renter share** = renting households / all households.

**Checks.** The interpolated City-wide median is within 0.5% of the published figure in every census; for
2011 the estimates match the published medians' order almost perfectly (Spearman 0.997). Neighbourhood
income ranks are stable across censuses (Spearman 0.92-0.97).

**Key numbers.** Median renter share 47%. Renter share is correlated with density (0.69) and with income
(-0.62); see `decisions.md` O6.

**In the model.** `income_pctile`, `renter_share` (z-scored; full, group *census*). Tests:
`tests/test_f9_f10_f11.py`.

## F11: Distance to the nearest open rapid-transit station

**What it measures.** How far the business is from the nearest subway or Scarborough RT station that was
**carrying passengers on the opening day**, a proxy for foot traffic and access.

**How it was made.**
1. **Station locations** from TTC schedule (GTFS) data: all subway/RT stops grouped by station name, the
   station point is the average of its platforms. The archived 2017-07-26 feed is used because it still
   includes Line 3 (Scarborough RT), which closed in 2023; the 6 Spadina-extension stations come from the
   current feed.
2. **Station dates** from `data/reference/ttc_station_dates.csv`: the Spadina extension counts from
   2017-12-17; Line 3 stations count until 2023-07-24.
3. For each opening, straight-line distance to the nearest station open on *d*, then its natural log.

**Checks.** A business near York University station opening before 2017-12-17 is about 4.1 km from the
nearest open station; one opening after it is about 0.4 km away, as expected. Every nearest station was
open on the opening date.

**Key numbers.** Median 1,170 m. 31.1% of openings are within 500 m of a station. Median by area: old
Toronto 562 m, Etobicoke 4,493 m.

**In the model.** `log_dist_station` (z-scored; full, group *transit*). Tests: `tests/test_f9_f10_f11.py`.

---

## The CSVs the model is trained on

Numbers in this section come from `data/final/dataset_report.txt` and the loader smoke test
(`python data_prep/model_data.py`), 2026-12-03 snapshot.

### How the files flow

```
data/features/fN_*.csv          one file per feature, 17,920 rows each (one per F0 opening)
        |  build_dataset.py: join on licence_no + opening_date, add labels and censoring
        v
data/final/openings.csv         one row per opening, every column (75)
        |  build_dataset.py: keep model-eligible openings, one row per observed licence-year
        v
data/final/person_period_e2.csv one row per opening per licence-year (25 columns)  <- the model is fitted on this
data/final/person_period_e1.csv   same, exit rule E1 (sensitivity)
data/final/person_period_e3.csv   same, exit rule E3 (sensitivity)
        |  model_data.load_model_data(): transform, scale on train, split
        v
X (design matrix), y (event), groups (nbhd140_id)  for train / validate / test
```

The feature files in `data/features/` are never read by the model directly; they are inputs to
`build_dataset.py`. Train on the `person_period_*.csv` tables, evaluate with `openings.csv`.

| File | One row is | Rows | Exits (events) | Used for |
|---|---|---|---|---|
| `openings.csv` | an opening (2010-2019) | 17,920 (+3,947 production) | 13,639 E2 exits by the snapshot (before split censoring) | Description, maps, and the evaluation frame (C-index, Brier) |
| `person_period_e2.csv` | an opening in one licence-year | 22,082 (+8,323) | 4,121 (+1,384) | **Main model fit** (baseline and full) |
| `person_period_e1.csv` | same | 20,987 (+8,156) | 5,173 (+1,570) | Sensitivity: exit = first licence cancelled |
| `person_period_e3.csv` | same | 22,082 (+8,323) | 1,454 (+494) | Sensitivity: exit = address goes dark |

Since decision A11 the same files also hold the evaluation-only **production** cohort (2022-23 openings, `split == "production"`): 3,947 more openings and, per table, the extra person-years shown in brackets. Every 2010-2019 row is unchanged. Production rows are never used for training or any modelling choice.


### Which openings get rows

An opening is **model-eligible** (`model_eligible` = 1 in `openings.csv`) when it is in the train,
validate or test split **and** has coordinates **and** a neighbourhood (`nbhd140_id`). 14,474 of the 14,529
openings in those splits are eligible; 55 are lost for having no coordinates. The 3,391 openings of
2018-19 (`split` = unused) never get rows.

An eligible opening then gets one row for each licence-year that is **fully resolved by its split's censor
date** *C*. Year *k* counts only if its renewal deadline (opening + *k* years + 6 months) plus the 180-day
still-open look-ahead is on or before *C*:

| Split | Opening years | Censor date *C* | Licence-years observed | Openings with rows | Rows (E2) | Events (E2) |
|---|---|---|---|---|---|---|
| train | 2010-2014 | 2016-01-01 | 1-4 (one row at 5) | 7,469 of 9,230 | 15,501 | 2,877 |
| validate | 2015 | 2017-12-31 | 1 (3 rows at 2) | 1,763 | 1,766 | 375 |
| test | 2016-2017 | 2019-12-31 | 1-2 (2 rows at 3) | 3,481 | 4,815 | 869 |

The 1,761 train openings with no rows are those opened from 2014-01-06 on: their first year is not yet
resolved by the train censor date, so they contribute nothing to the fit (their outcome would use
information from after 2016-01-01).

### What one business looks like in `person_period_e2.csv`

A business that opened in 2011 and exited in its second licence-year has two rows (illustrative values):

| licence_no | opening_date | split | k | event | is_eating | ... | log_dist_station | nbhd140_id |
|---|---|---|---|---|---|---|---|---|
| B-example | 2011-03-14 | train | 1 | 0 | 1 | ... | 6.81 | 77 |
| B-example | 2011-03-14 | train | 2 | **1** | 1 | ... | 6.81 | 77 |

A business still open when observation stops has rows up to its last observed year, all with
`event` = 0 (it is censored). Rules checked by the build for every table: at most one event per business,
the event is on its last row, `k` runs 1, 2, ... with no gaps, and no row lies beyond the censor rule.

**Every feature is fixed at the opening date**, so its value is the same on every row of a business. Only
`k` (which year) and `event` (did it exit this year) change from row to row. The hazard model learns the
yearly exit probability from `k` and the features.

### The 25 columns of a person-period table

| Column(s) | What it is | In the model as |
|---|---|---|
| `licence_no`, `opening_date` | Key: identifies the opening (joins back to `openings.csv`) | Not used |
| `business_id` | E2-linked business id (= `licence_no` of its first licence) | Not used; the planned resampling unit for the paired bootstrap |
| `split` | train / validate / test | Selects the rows of each split |
| `k` | Licence-year 1, 2, 3, ... | One dummy per year `k_1`...`k_4`, no intercept (the baseline hazard) |
| `event` | 1 = exited in this licence-year | **Target** `y` |
| 18 feature columns | Raw feature values, below | Design columns `X` |
| `nbhd140_id` | Neighbourhood (F7) | Not a feature: cluster for the standard errors (`groups`) |

The 18 feature columns are stored **raw** (counts as counts, distances as written by F11). They are
transformed only when the loader builds `X`:

| CSV column | Feature | Transform in `model_data.py` | Design column(s) | Baseline | Full |
|---|---|---|---|---|---|
| `is_eating` | F1 | none (0/1 flag) | `is_eating` | yes | yes |
| `is_chain` | F2 | none (0/1 flag) | `is_chain` | yes | yes |
| `n_operator_prior_licences` | F2 | log1p, z-score | same name | yes | yes |
| `operator_has_prior_cancel` | F2 | none (0/1 flag) | same name | yes | yes |
| `opening_season` | F3 | one-hot, Winter dropped | `opening_season_Spring`, `_Summer`, `_Fall` | yes | yes |
| `opening_year_c` | F3 | none (years since 2010) | same name | yes | yes |
| `dens_same_cat_0_100m` | F4 | log1p, z-score | same name | | yes |
| `dens_same_cat_100_250m` | F4 | log1p, z-score | same name | | yes |
| `dens_same_cat_250_500m` | F4 | log1p, z-score | same name | | yes |
| `n_food_same_addr` | F6 | log1p, z-score | same name | | yes |
| `shared_addr` | F6 | none (0/1 flag) | same name | | yes |
| `is_core` | F7 | none (0/1 flag) | same name | | yes |
| `pop_density` | F9 | log1p, z-score | same name | | yes |
| `income_pctile` | F10 | z-score | same name | | yes |
| `renter_share` | F10 | z-score | same name | | yes |
| `log_dist_station` | F11 | z-score (already a log) | same name | | yes |
| `n_other_cat_0_250m` | F5 | log1p, z-score | same name | | toggle: `full+other_food_context` |
| `any_insp_prior` | F8 | none (0/1 flag) | same name | | sensitivity: `full+dinesafe_history` |

z-score means and standard deviations are computed on the **train rows only** and applied unchanged to
validate and test, so nothing about the later splits leaks into the scaling.

### From the CSV to the design matrix

`load_model_data("e2", "full")` (or `"baseline"`, or any combination such as `"full-census"`) does this:

1. Reads `person_period_e2.csv` (or `_e1` / `_e3`).
2. Drops licence-years above `max_k` = 4. This removes the single train row at *k* = 5 (an opening of
   1-3 January 2010), which would give a dummy fitted on one row. Train goes from 15,501 to **15,500** rows.
3. Drops rows with a missing value in any **full** feature, from every feature set, so baseline and full
   are fitted on exactly the same openings. Today nothing is dropped (no missing values in any model
   column).
4. Fits the transforms on train, builds `X` for each split, and returns `y` = `event` and
   `groups` = `nbhd140_id`.

Result for E2:

| Split | Rows | Openings | Events | Baseline `X` columns | Full `X` columns |
|---|---|---|---|---|---|
| train | 15,500 | 7,469 | 2,877 | 12 | 22 |
| validate | 1,766 | 1,763 | 375 | 12 | 22 |
| test | 4,815 | 3,481 | 869 | 12 | 22 |

Baseline = 4 year dummies + 8 business columns. Full = those 12 + 10 location columns.

### Evaluation uses `openings.csv`, not the person-period rows

C-index and Brier score are per business, so the loader also builds one row per eligible opening with at
least one observed year (`md.test.openings`), from `openings.csv`:

| Column | Meaning |
|---|---|
| `time` | Last observed licence-year |
| `event` | 1 = exited in year `time` |
| `known_h1`, `known_h2` | Status at the 1st / 2nd renewal is known (exited by then, or observed through it) |
| `exit_by_h1`, `exit_by_h2` | Exited by the 1st / 2nd renewal |

To predict survival to the *h*-th renewal, `md.horizon_X("test", h)` builds rows *k* = 1..*h* for every
test opening; S(*h*) is the product of (1 − predicted hazard) over those rows.

### Columns in `openings.csv` that are never trained on

`openings.csv` keeps 75 columns; only the 18 above (plus `nbhd140_id`) reach the person-period tables.
The rest are for description, checking and maps:

- **Location and geocoding:** address, building key, coordinates (`x_2952`, `y_2952`, `lat`, `lon`),
  ward, `geocode_method`, `nbhd140_name`, `former_municipality`.
- **The raw counts behind model columns:** `n_same_cat_*` (F4 densities are these divided by ring area),
  `n_chain_other_addr`, `dist_station_m`, `income_rank`, `census_year`, `nearest_station`,
  `station_within_500m`, `n_same_type_same_addr`, `n_retail_food_0_250m`, F8 inspection counts.
- **Labels and censoring:** `e2_exit`, `exit_date`, `exit_year`, the E1/E3 equivalents,
  `e3_censor_year`, `label_censor_date`, `k_observed`, `has_coords`, `model_eligible`.
- **`dinesafe_matched`** uses records dated after the opening; it is a coverage flag and must never be a
  model input.
