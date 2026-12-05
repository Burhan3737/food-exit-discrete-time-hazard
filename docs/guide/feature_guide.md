---
title: "Food-Business Exit in Toronto"
subtitle: "Team guide to the features: where each one comes from, how it is built, which columns it gives, and what we do next"
date: "Data snapshot 2026-12-03 · CP610 team project"
---

# What this guide is for {.newpage}

This guide walks through the dataset we built for the project, one feature at a time, in plain language.
For each feature it answers four questions:

1. **Which dataset** does it come from? (with a link to the source)
2. **What steps** turn the raw data into the feature?
3. **Which columns** does it produce, and which of them go into the model?
4. **Where is the code** and the test that checks it? (with a link to the file on GitHub)

The last sections explain the CSV files the model is trained on and list the **next steps**.

Every blue link in this PDF is clickable. The full list of links is also printed in the
[Links](#links) section at the end, so a printed copy works too.

| If you want... | Open |
|---|---|
| The code, everything in one place | [GitHub repository][repo] |
| How to install and run it | [`README.md`][readme] |
| The exact definition of every column | [`docs/data_dictionary.md`][dict] |
| Why each design choice was made, and what is still open | [`docs/decisions.md`][decisions] |
| The same content as this guide, as a markdown file | [`docs/features.md`][featuresmd] |

## The project in one minute

**Research question.** Do location features (competition nearby, the building, the neighbourhood,
transit) help predict **when** a Toronto food business closes, compared with business details alone?

**What we predict.** For every food business that opened in Toronto between 2010 and 2019, and for each
year after it opened (its 1st licence-year, 2nd, 3rd, ...), the chance that it **closes in that year**.
This is called a *discrete-time hazard model*.

**The model.** A logistic-style regression (a binomial GLM with a *cloglog* link) fitted twice:

| Model | Features | Question it answers |
|---|---|---|
| **Baseline** | Business details only: food type, chain, owner history, opening season and year (F1-F3) | How well can we predict closing without knowing where the business is? |
| **Full** | Baseline + location: competition, same building, core vs suburbs, census, transit (F4, F6, F7, F9-F11) | Does adding location improve the prediction? |

**The difference between Baseline and Full is our answer.**

## The one rule every feature follows

::: note
**"As of the opening date."** Each feature describes the business **on the day it opened**, using only
information dated **before** that day. Nothing from the future is allowed to leak in.

- A neighbouring licence counts only if it was **issued before** the opening and **not yet cancelled**.
- Census values come from the last census taken **before** the opening.
- A subway station counts only if it was **carrying passengers** on the opening day.
- Every feature that depends on dates has a test in [`tests/`][tests] that checks this.
:::

# The data we use {.newpage}

All of it is public. Everything except the TTC opening-date pages is **City of Toronto Open Data**.
[`download.py`][download] fetches every file, and [`data/manifest.json`][manifest] records what was
downloaded, when, and its SHA-256 fingerprint, so the exact files can be checked later.

| # | Dataset | What is in it | Used for | Source |
|--|--------|------------|----------|------|
| D1 | **Business Licences and Permits** | Every Toronto business licence: number, category, operating name, owner (client) name, address, ward, issued and cancelled dates | The openings themselves, exits, food type, chains, owner history, neighbours, same building | [open.toronto.ca][d-lic] |
| D2 | **Address Points** | Every street address in Toronto with coordinates; malls link their several addresses to one "root" point; former municipality | Turning addresses into map points; one key per building; core vs suburbs | [open.toronto.ca][d-ap] |
| D3 | **Neighbourhoods (historical 140)** | Boundaries of the 140 social-planning neighbourhoods | Which neighbourhood each business is in | [open.toronto.ca][d-nb] |
| D4 | **DineSafe** (current + historical) | Food-safety inspections since 2001, with address and coordinates (about 339,000) | Backup geocoding; inspection history (sensitivity only) | [open.toronto.ca][d-ds] |
| D5 | **Neighbourhood Profiles** 2006 / 2011 / 2016 (140 model) | Census counts per neighbourhood: population, land area, households by income bracket, renters | Population density, income, renter share | [open.toronto.ca][d-np] |
| D6 | **TTC Routes and Schedules** (GTFS, current feed) | Every TTC stop with coordinates | Locations of the 6 Spadina-extension stations | [open.toronto.ca][d-gtfs] |
| D7 | **TTC GTFS archived 2017-07-26** | The same feed as it was in 2017, still including Line 3 (Scarborough RT, closed 2023) | Locations of all other stations | [Internet Archive copy][d-gtfs17] |
| D8 | **TTC official opening dates** | When each subway segment opened | Built by hand into [`ttc_station_dates.csv`][stationdates] | [TTC opening dates][ttc-dates] · [Spadina extension][ttc-spadina] |

### Which dataset feeds which feature

<div class="matrix">

| Dataset | F0 | F1 | F2 | F3 | F4 | F5 | F6 | F7 | F8 | F9 | F10 | F11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D1 Business licences | ● | ● | ● | ● | ● | ● | ● | | | | | |
| D2 Address Points | ● | | | | ● | ● | ● | ● | ● | | | |
| D3 Neighbourhoods 140 | | | | | | | | ● | | ● | ● | |
| D4 DineSafe | ● | | | | | | | | ● | | | |
| D5 Neighbourhood Profiles | | | | | | | | | | ● | ● | |
| D6-D8 TTC | | | | | | | | | | | | ● |

</div>

F4 and F5 use the Address Points through the coordinates F0 gives every licence. F9 and F10 use the
neighbourhood from F7 to look up the census.

## How the pipeline runs {.newpage}

One command, `python run_pipeline.py`, runs every step in order (about 6 minutes). See
[`run_pipeline.py`][runpipe].

<div class="flow">
<div class="step"><b>1. Download</b>D1-D7 into <code>data/raw/</code><br><a href="https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/data_prep/download.py">download.py</a></div>
<div class="arrow">→</div>
<div class="step"><b>2. F0 openings</b>clean, geocode, link licences into businesses, label exits<br>17,920 openings</div>
<div class="arrow">→</div>
<div class="step"><b>3. F1-F11</b>one script per feature, one CSV per feature in <code>data/features/</code></div>
<div class="arrow">→</div>
<div class="step"><b>4. Build dataset</b>join all features; one row per business per year<br><code>data/final/</code></div>
<div class="arrow">→</div>
<div class="step"><b>5. Load for the model</b>transform, scale on train, split<br><code>X</code>, <code>y</code></div>
</div>

Every feature file has **one row per opening** (17,920 rows) and is joined to F0 on the key
`licence_no` + `opening_date`. Each script also writes a short report, `data/features/fN_report.txt`,
which is where the numbers in this guide come from.

## Shared building blocks

Several features need the same three things, so they are made once in [`common.py`][common].

**1. Cleaning names and addresses.** So that the same business or address written two ways still matches.

- Names: upper-case, accents removed, `&` becomes `AND`, punctuation and legal words (`INC`, `LTD`,
  `CORP`, ...) dropped. Example: `Café Roma Inc.` becomes `CAFE ROMA`.
- Addresses: unit numbers, postal codes and punctuation removed; street types and directions written the
  Address Points way. Example: `123 Queen Street West, Unit 2` becomes `123 QUEEN ST W`.

**2. Geocoding (address to map point).** Each cleaned address is matched to an Address Point (D2). The
steps are tried in order, stopping at the first that works:

1. **Exact** match (if the address exists in two wards, the licence's ward decides).
2. **Number fix:** simplify the house number (`325B` to `325`, `1060-62` to `1060`) and try again.
3. **Nearest number** on the same street and side (odd/even), within ±20, in the same ward.
4. **DineSafe** (D4): use the coordinates DineSafe gives for the same address.

Result: **94.3%** matched exactly, **99.6%** got coordinates, 65 openings have none. All distances are in
metres in [EPSG:2952][epsg] (a flat map projection for Toronto).

**3. Building key.** A mall has one building but several street numbers. Address Points links them to one
"root" point, and that root id is the building key, so every business in the same mall shares one key.

# The features, one by one {.newpage}

Colour of the left edge: <span class="tag t-f0">Base</span> the openings table,
<span class="tag t-base">Baseline</span> business details (in both models),
<span class="tag t-loc">Full</span> location (full model only),
<span class="tag t-other">Not in main model</span> built but used only as a toggle or sensitivity check.
Column names in **bold** are the ones the model uses; the rest are kept for description and checks.

### F0 · The openings table <span class="tag t-f0">Base</span>

::: card
**In one line.** One row per food business that opened in 2010-2019: where it is, which split it is in,
and whether and when it closed. Every other feature is one row per F0 opening.

**Datasets.** D1 business licences, D2 Address Points, D4 DineSafe (backup geocoding).

**Steps.**

1. Keep fixed-location food licences: *Eating or Drinking Establishment*, *Expanded Eating/Drinking*,
   *Take-out or Retail Food*. Food trucks, carts and patio permits are left out. Drop broken rows
   (cancelled before issued, future dates, outside Toronto). **63,515 food licences** remain.
2. Clean and geocode every licence and give it a building key (see "Shared building blocks").
3. **Link licences into businesses (rule E2).** The City sometimes cancels a licence and issues a new one
   to what is really the same business. A cancelled licence is linked to a new licence at the **same
   building**, issued **30 days before to 180 days after** the cancellation, with the **same cleaned
   operating name or owner name**.
4. **Opening date** = issue date of the business's first licence. Keep 2010-2019: **17,920 openings**.
5. **Exit (E2):** every licence of the business is cancelled, and the last cancellation is at least
   180 days before the data snapshot (otherwise it might still be renewed). **76.1%** had exited.
6. **Exit year:** licences are cancelled at the missed yearly renewal, so
   `exit_year = ceil((exit date - opening date - 6 months) / 1 year)`, at least 1.
7. **Split by opening year:** train 2010-14, validate 2015, test 2016-17; 2018-19 not used.

**Other exit rules, for sensitivity checks.** **E1:** the first licence was cancelled (no linking).
**E3:** an E2 exit **and** no food licence of any kind followed at that building (the address "goes dark").

**Output.** `data/features/f0_openings.csv` (one row per opening) and `f0_licences.csv` (every food
licence). Main columns: `licence_no`, `opening_date`, `business_id`, `split`, `category`,
`building_key`, `x_2952`, `y_2952`, `lat`, `lon`, `geocode_method`, `e2_exit`, `exit_date`, `exit_year`.

**In the model.** F0 gives the rows, the split and the target (`event`), not a predictor.

**Privacy.** Owner names are used only for linking in step 3 and are never written to any output.

**Code.** [`f0_openings.py`][f0] · test [`test_f0.py`][t0]
:::

### F1 · Food type <span class="tag t-base">Baseline</span>

::: {.card .base}
**In one line.** Is it a sit-down **eating/drinking** place or a **take-out/retail** food shop? Different
business models, different costs, different customers.

**Dataset.** D1 business licences (the category of the opening licence).

**Steps.**

1. Take the category of the business's first licence.
2. Map it to `EATING_DRINKING` (Eating or Drinking, Expanded Eating/Drinking) or `TAKEOUT_RETAIL`.
3. `is_eating` = 1 for eating/drinking, 0 otherwise.

**Output.** `data/features/f1_category.csv`: `food_type`, **`is_eating`**.

**Key numbers.** 58.5% eating/drinking (about 64% in 2010-11, about 55% in 2016-19).

**Code.** [`f1_category.py`][f1] · test [`test_f1.py`][t1]
:::

### F2 · Chain and owner history <span class="tag t-base">Baseline</span>

::: {.card .base}
**In one line.** Is the business a **chain**? Has the same **owner** run other food businesses before, and
did any of them close?

**Dataset.** D1 business licences (operating name, owner name, building key from F0).

**Steps.**

1. **Chain.** Count the distinct *other* buildings where the same cleaned operating name held a food
   licence issued **before** the opening (`n_chain_other_addr`). `is_chain` = 1 if that count is 5 or more.
2. **Owner history.** Find food licences of *other* businesses with the same cleaned owner name, issued
   before the opening (`n_operator_prior_licences`). Count how many of those were cancelled before the
   opening; `operator_has_prior_cancel` = 1 if any.
3. Empty names never match anything (`operator_name_missing` = 1 flags them).

**Output.** `data/features/f2_operator_history.csv`: `n_chain_other_addr`, **`is_chain`**,
**`n_operator_prior_licences`**, `n_operator_prior_cancels`, `operator_has_prior_licence`,
**`operator_has_prior_cancel`**, `operator_name_missing`.

**Key numbers.** 11.6% are chains (255 chain names). 22.2% have an owner with earlier food licences; 14.5%
an owner with an earlier closure. 35.5% of owners are numbered Ontario companies, which limits matching.

**Code.** [`f2_operator_history.py`][f2] · test [`test_f2.py`][t2]
:::

### F3 · Opening time <span class="tag t-base">Baseline</span>

::: {.card .base}
**In one line.** The season and the year the business opened. Season captures openings timed around busy
periods; year captures change over time (economy, rules, data coverage).

**Dataset.** None extra: computed from the F0 opening date.

**Steps.**

1. Month of the opening date, then season: Dec-Feb Winter, Mar-May Spring, Jun-Aug Summer, Sep-Nov Fall.
2. `opening_year_c` = year - 2010 (a simple yearly trend).

**Output.** `data/features/f3_opening_time.csv`: `opening_month`, **`opening_season`**, `opening_year`,
**`opening_year_c`**.

**Key numbers.** Winter 4,029, Spring 4,934, Summer 4,534, Fall 4,423 openings.

**Code.** [`f3_opening_time.py`][f3] · test [`test_f3.py`][t3]
:::

### F4 · Same-type competition nearby <span class="tag t-loc">Full: competition</span>

::: {.card .loc}
**In one line.** How many food businesses **of the same type** (F1) were already open around the new
business on its opening day: the direct competition.

**Datasets.** D1 business licences, with coordinates from F0 (D2).

**Steps.**

1. Take every food licence **open on the opening day** (issued before, not yet cancelled).
2. Measure the straight-line distance from the opening to each one.
3. Count **distinct businesses** in three rings: **0-100 m**, **100-250 m**, **250-500 m**. A business
   with several licences nearby is counted once, in the ring of its nearest licence.
4. Leave out the business itself and everything in its own building (F6 counts those).
5. Divide each count by the ring's area (0.031, 0.165, 0.589 km²) to get **density per km²**, so the
   rings can be compared.

**Output.** `data/features/f4_same_category.csv`: `n_same_cat_0_100m`, `n_same_cat_100_250m`,
`n_same_cat_250_500m`, **`dens_same_cat_0_100m`**, **`dens_same_cat_100_250m`**,
**`dens_same_cat_250_500m`**.

**Key numbers.** Median counts 3 (0-100 m), 7 (100-250 m), 13 (250-500 m). Within 100 m the downtown
core averages 7.8 same-type businesses vs 1.8 in the suburbs.

**Code.** [`f4_f5_neighbours.py`][f4] · test [`test_f4_f5.py`][t4]
:::

### F5 · Other-type food nearby <span class="tag t-other">Toggle only</span>

::: {.card .other}
**In one line.** How many food businesses of the **other** type are within 250 m (for a restaurant, the
nearby take-out shops, and the reverse). It describes how much of a "food street" the location is.

**Datasets.** Same as F4.

**Steps.** Same method and rules as F4, one ring (0-250 m), the other food type. A second column counts
take-out/retail businesses whatever the opening's type (the wording on our original feature sheet).

**Output.** `data/features/f5_other_category.csv`: `n_other_cat_0_250m`, `n_retail_food_0_250m`.

**Key numbers.** Median 10 within 250 m; core 24.0 on average vs 6.1 in the suburbs.

**In the model.** **Not** in Full yet: open decision O5. Switch it on with
`feature_set="full+other_food_context"`.

**Code.** [`f4_f5_neighbours.py`][f4] · test [`test_f4_f5.py`][t4]
:::

### F6 · Food businesses in the same building <span class="tag t-loc">Full: same building</span>

::: {.card .loc}
**In one line.** How many other food businesses were already open **in the same building** on the opening
day. A food-court stall lives in a very different setting from a standalone shop.

**Datasets.** D1 business licences, D2 Address Points (the building key).

**Steps.**

1. Use the building key (one key per mall, see "Shared building blocks").
2. Count the *other* businesses with a food licence open on the opening day under that key.
3. `shared_addr` = 1 if there is at least one. `n_same_type_same_addr` counts only the same food type.

**Output.** `data/features/f6_same_address.csv`: **`n_food_same_addr`**, `n_same_type_same_addr`,
**`shared_addr`**.

**Key numbers.** 53.0% share their building with at least one other food business. Median 1, with a long
tail: food courts such as Scarborough Town Centre reach 66-69.

**Code.** [`f6_same_address.py`][f6] · test [`test_f6.py`][t6]
:::

### F7 · Region: core vs suburbs, neighbourhood <span class="tag t-loc">Full: region</span>

::: {.card .loc}
**In one line.** Where in the city the business is: the **former municipality** (before the 1998
amalgamation) and which of the **140 neighbourhoods**.

**Datasets.** D2 Address Points (former municipality), D3 neighbourhood boundaries.

**Steps.**

1. Former municipality from the matched Address Point; if the opening has coordinates but no Address
   Point, the nearest Address Point within 100 m.
2. Neighbourhood by point-in-polygon on the 140 boundaries; a point just outside every polygon gets the
   nearest one within 100 m.
3. `is_core` = 1 if the former municipality is the old City of Toronto.

**Output.** `data/features/f7_region.csv`: `former_municipality`, **`is_core`**, `nbhd140_id`,
`nbhd140_name`, `region_flag`.

**Key numbers.** 52.0% of openings are in the core; all 140 neighbourhoods have openings (5 to 1,033).

**In the model.** `is_core` is a feature. `nbhd140_id` is **not** a feature: it groups businesses for the
standard errors (businesses in one neighbourhood are not independent) and joins the census (F9, F10).

**Code.** [`f7_region.py`][f7] · test [`test_f7.py`][t7]
:::

### F8 · DineSafe inspection history <span class="tag t-other">Sensitivity only</span>

::: {.card .other}
**In one line.** Had the building already been inspected by DineSafe before the opening, i.e. was it an
established food premises?

**Datasets.** D4 DineSafe (2001-present), D2 Address Points.

**Steps.**

1. Stack every DineSafe file (about 339,000 inspections) and geocode them the same way as the licences.
2. DineSafe has no licence number, so match by **building key**, or within 25 m when the DineSafe address
   has no Address Point.
3. Count inspections at the building in the 3 and 5 years before the opening; `any_insp_prior` = 1 if any
   inspection at all before it.

**Output.** `data/features/f8_dinesafe.csv`: `n_insp_prior3y`, `n_insp_prior5y`, `any_insp_prior`,
`dinesafe_matched`.

**Why not in the main model.** It is **survivor-biased**: businesses that close quickly are often never
inspected (14.3% of licences cancelled within 2 years match DineSafe by name, vs 61.8% of active ones),
and coverage grows over time (30% of 2010 openings vs 55% of 2019 openings). `dinesafe_matched` uses
records from after the opening and must **never** be a model input.

**Key numbers.** 41.4% have a prior inspection at their building.

**Code.** [`f8_dinesafe.py`][f8] · test [`test_f8.py`][t8]
:::

### F9 · Population density <span class="tag t-loc">Full: census</span>

::: {.card .loc}
**In one line.** People per km² in the business's neighbourhood: a proxy for local customers on foot.

**Datasets.** D5 Neighbourhood Profiles, with the neighbourhood from F7.

**Steps.**

1. Pick the census in force at the opening: the last one whose Census Day is before it (2006-05-16,
   2011-05-10, 2016-05-10). So 2010 openings use 2006, 2012-15 use 2011, 2017-19 use 2016.
2. Take that census's population for the opening's neighbourhood.
3. Divide by the neighbourhood's land area (the 2016 value for every year: boundaries did not change and
   three 2006 values are wrong).

**Check.** Neighbourhood populations add up to the City total (2011, 2016 exactly; 2006 within 0.07%).

**Output.** `data/features/f9_f10_census.csv`: `census_year`, **`pop_density`**.

**Key numbers.** Median 6,144 people/km² (921 to 44,321).

**Code.** [`f9_f10_census.py`][f9] · test [`test_f9_f10_f11.py`][t9]
:::

### F10 · Neighbourhood income and renters <span class="tag t-loc">Full: census</span>

::: {.card .loc}
**In one line.** How well-off the neighbourhood is, and how much of it rents, from the same census as F9.

**Datasets.** D5 Neighbourhood Profiles.

**Steps.**

1. The census gives household counts per **income bracket**, not the median. Find the bracket holding the
   middle household and interpolate inside it to estimate the median household income.
2. **Rank** the 140 neighbourhoods within that census year (1 = poorest, 140 = richest);
   `income_pctile` = rank / 140. Ranks avoid inflation and the different brackets of each census.
3. **Renter share** = renting households / all households.

**Checks.** The estimated City-wide median is within 0.5% of the published figure in every census; for
2011 the estimates follow the published medians' order almost exactly (Spearman 0.997).

**Output.** `data/features/f9_f10_census.csv`: `income_rank`, **`income_pctile`**, **`renter_share`**.

**Key numbers.** Median renter share 47%. Renter share is correlated with density (0.69) and income
(-0.62): open decision O6.

**Code.** [`f9_f10_census.py`][f9] · test [`test_f9_f10_f11.py`][t9]
:::

### F11 · Distance to the nearest open subway station <span class="tag t-loc">Full: transit</span>

::: {.card .loc}
**In one line.** How far the business is from the nearest subway or Scarborough RT station that was
**carrying passengers on the opening day**: a proxy for foot traffic and access.

**Datasets.** D6 and D7 TTC GTFS feeds (locations), D8 TTC opening dates
([`ttc_station_dates.csv`][stationdates]).

**Steps.**

1. **Station locations:** group all subway/RT stops by station name; the station point is the average of
   its platforms. The 2017 archived feed is used because it still has Line 3; the 6 Spadina-extension
   stations come from the current feed.
2. **Station dates:** the Spadina extension counts from 2017-12-17; Line 3 counts until 2023-07-24.
3. For each opening: straight-line distance to the nearest station open that day, then its natural log.

**Check.** Near York University station, an opening before 2017-12-17 is about 4.1 km from the nearest
open station, one after it about 0.4 km.

**Output.** `data/features/f11_station.csv`: `dist_station_m`, **`log_dist_station`**,
`station_within_500m`, `nearest_station`.

**Key numbers.** Median 1,170 m; 31.1% within 500 m. Median old Toronto 562 m, Etobicoke 4,493 m.

**Code.** [`f11_station.py`][f11] · test [`test_f9_f10_f11.py`][t9]
:::

# From features to the training data {.newpage}

## The files, in order

| File | One row is | Rows | Exits | What we use it for |
|---|---|---|---|---|
| `data/features/fN_*.csv` | an opening | 17,920 each (+3,947 production) | | Inputs to the build step only; the model never reads them |
| `data/final/openings.csv` | an opening, all 75 columns | 17,920 (+3,947 production) | 13,639 (E2, by the snapshot) | Description, maps, and **evaluation** (C-index, Brier) |
| `data/final/person_period_e2.csv` | an opening in one licence-year | 22,082 (+8,323) | 4,121 (+1,384) | **Training the main model** (Baseline and Full) |
| `data/final/person_period_e1.csv` | same, exit rule E1 | 20,987 (+8,156) | 5,173 (+1,570) | Sensitivity check |
| `data/final/person_period_e3.csv` | same, exit rule E3 | 22,082 (+8,323) | 1,454 (+494) | Sensitivity check |

Numbers in brackets are the **production** businesses (opened 2022-23), added later only to test the finished model on today's businesses. They are never used for training, and the 2010-2019 rows did not change.

Built by [`build_dataset.py`][build]; loaded for the model by [`model_data.py`][modeldata]. The full
report is `data/final/dataset_report.txt`.

## One row per business per year

The model learns "chance of closing **this** year", so each business is written out as one row per
licence-year it was watched. A business that opened in 2011 and closed in its 2nd year
(illustrative values):

| licence_no | opening_date | split | k | event | is_eating | ... | log_dist_station | nbhd140_id |
|---|---|---|---|---|---|---|---|---|
| B-example | 2011-03-14 | train | 1 | 0 | 1 | ... | 6.81 | 77 |
| B-example | 2011-03-14 | train | 2 | **1** | 1 | ... | 6.81 | 77 |

- `k` = which licence-year (1, 2, 3, ...). `event` = 1 only on the year it closed.
- A business still open when watching stops has all `event` = 0 (it is *censored*).
- The features never change from row to row: they describe the opening day.

## Who gets rows, and for how many years

A business gets rows only if it is in train, validate or test, has coordinates and a neighbourhood
(14,474 of 14,529; 55 have no coordinates). Each split stops watching at its **censor date**, so no
label uses information from later on. A year counts only once its renewal deadline plus 180 days has
passed by that date.

| Split | Opened | Censor date | Years watched | Businesses with rows | Rows | Exits |
|---|---|---|---|---|---|---|
| train | 2010-2014 | 2016-01-01 | 1-4 | 7,469 of 9,230 | 15,501 | 2,877 |
| validate | 2015 | 2017-12-31 | 1 only | 1,763 | 1,766 | 375 |
| test | 2016-2017 | 2019-12-31 | 1-2 | 3,481 | 4,815 | 869 |

::: note
**Worth knowing for the report.** 1,761 of the 1,771 train openings from 2014 (every one from 2014-01-06
on) have **no rows**: their first year is not finished by the train censor date. So the model is in
practice trained on **2010-2013 openings**. Validation can only score the 1st renewal (open decision O1).
:::

## Every training column, and what happens to it

The 25 columns of a person-period file: `licence_no`, `opening_date`, `business_id`, `split` (identifiers),
`k` (year), `event` (the **target**), 18 feature columns, and `nbhd140_id` (cluster, not a feature).
Feature values are stored **raw**; [`model_data.py`][modeldata] transforms them when it builds `X`:

| CSV column | From | Transform | Baseline | Full |
|---|---|---|---|---|
| `k` | build step | one 0/1 column per year (`k_1`...`k_4`), no intercept | ● | ● |
| `is_eating` | F1 | none (0/1) | ● | ● |
| `is_chain` | F2 | none (0/1) | ● | ● |
| `n_operator_prior_licences` | F2 | log(1 + x), then z-score | ● | ● |
| `operator_has_prior_cancel` | F2 | none (0/1) | ● | ● |
| `opening_season` | F3 | 3 columns Spring / Summer / Fall (Winter = reference) | ● | ● |
| `opening_year_c` | F3 | none (years since 2010) | ● | ● |
| `dens_same_cat_0_100m`, `_100_250m`, `_250_500m` | F4 | log(1 + x), then z-score | | ● |
| `n_food_same_addr` | F6 | log(1 + x), then z-score | | ● |
| `shared_addr` | F6 | none (0/1) | | ● |
| `is_core` | F7 | none (0/1) | | ● |
| `pop_density` | F9 | log(1 + x), then z-score | | ● |
| `income_pctile`, `renter_share` | F10 | z-score | | ● |
| `log_dist_station` | F11 | z-score (already a log) | | ● |
| `n_other_cat_0_250m` | F5 | log(1 + x), then z-score | | toggle |
| `any_insp_prior` | F8 | none (0/1) | | sensitivity |

**z-score** = subtract the mean and divide by the standard deviation, both computed on the **train rows
only**, then applied unchanged to validate and test. This keeps later data out of the scaling.

## What the loader returns

```python
import sys; sys.path.insert(0, "data_prep")
from model_data import load_model_data
md = load_model_data("e2", "full")        # or "baseline", "full-census", "full+other_food_context"
md.train.X, md.train.y, md.train.groups   # design matrix, event (0/1), nbhd140_id
md.test.openings                          # one row per business, for C-index / Brier
md.horizon_X("test", 2)                   # rows k = 1..2 per test business, for survival to 2nd renewal
```

It drops years above 4 (a single train row at year 5) and, so that Baseline and Full use exactly the same
businesses, any row missing a Full feature (none today). For E2:

| Split | Rows | Businesses | Exits | Baseline `X` columns | Full `X` columns |
|---|---|---|---|---|---|
| train | 15,500 | 7,469 | 2,877 | 12 | 22 |
| validate | 1,766 | 1,763 | 375 | 12 | 22 |
| test | 4,815 | 3,481 | 869 | 12 | 22 |

Baseline = 4 year columns + 8 business columns. Full = those 12 + 10 location columns.

# Next steps {.newpage}

## Where we are

| Step | State |
|---|---|
| Data download, F0-F11, final training files | **Done.** `python run_pipeline.py`, 79 tests pass |
| Loader with train-only scaling | **Done.** Baseline and Full fits converge |
| Model fitting and evaluation | **Next** |
| Final report (IEEE LaTeX, ≤ 10 pages, reproducible code) | **Due Thu Dec 17, 2026** |

## Modelling and evaluation, in order

1. **Fit Baseline and Full on train**: binomial GLM with cloglog link, standard errors clustered by
   neighbourhood ([statsmodels GLM][sm-glm]):

    ```python
    import statsmodels.api as sm
    fam = sm.families.Binomial(link=sm.families.links.CLogLog())
    fit = sm.GLM(md.train.y, md.train.X, family=fam).fit(
        cov_type="cluster", cov_kwds={"groups": md.train.groups})
    ```

2. **Check on validate** (1st renewal only unless O1 changes), then **score once on test**.
3. **Metrics** at the 1st and 2nd renewal: **C-index** (does the model rank who closes first correctly?),
   **Brier score** (how close are the predicted probabilities to what happened?), and a **calibration**
   plot. Use `md.test.openings` (`known_h1`, `exit_by_h1`, ...) and `md.horizon_X`.
4. **Is Full really better?** Paired bootstrap over businesses (resample `business_id`), giving a
   confidence interval for Full minus Baseline.
5. **Which location group matters?** Ablation: Baseline + one group at a time, and Full minus one group at
   a time (`feature_sets.ablation_sets("add_one")` / `("leave_one_out")`).
6. **Robustness.** Re-run with exit rules E1 and E3 (`load_model_data("e1", ...)`), with F8
   (`"full+dinesafe_history"`) and with F5 (`"full+other_food_context"`).
7. **Core vs suburbs.** Compare performance and effects in the two areas.
8. **Failure maps.** Map where the model's errors fall.
9. **Write the report**: every claim backed by one of the experiments above.

## Decisions the team still has to make

From [`docs/decisions.md`][decisions] §3.

| # | Question | Now | Suggestion |
|--|------------|------|----------|
| O1 | Validate only sees the 1st renewal (2015 openings, censor 2017-12-31) | 1st renewal only | Move the validate censor to 2018-12-31 if we want 2nd-renewal metrics on validate |
| O2 | 2014 openings have no train rows (see the note above) | No rows | Say "train = 2010-2013 openings" in the report |
| O3 | **Manual audit of the exit rule** (~200 cases, Cohen's kappa) | **Not done** | Do it before calling E2 "business exit" in the report |
| O4 | Census as of Census Day or release date? | Census Day | Keep, or switch in `f9_f10_census.py` |
| O5 | Put F5 in the Full model? | Toggle only | Decide from the ablation |
| O6 | Density, income and renter share are correlated | All three in | Check VIFs; maybe drop renter share |
| O7 | Food-court counts have a long tail (up to 69) | log(1 + x) | Keep, or cap |

## Things we must not change

These are frozen in [`docs/decisions.md`][decisions] §1, so results stay honest:

- The E2 linking window and name matching, the splits and the censor dates.
- The "as of the opening date" rule for every feature.
- F8 stays sensitivity-only. Transforms and scaling are fitted on train only.
- Owner names are used for matching only; never in outputs, reports or commits.

# Glossary

| Term | Meaning |
|---|---|
| Opening | A food business's start: the issue date of its first licence |
| Licence-year (`k`) | The 1st, 2nd, 3rd ... year after opening, ending at each yearly renewal deadline |
| Exit / event | The business closed (rule E2 unless stated); `event` = 1 on the year it happened |
| E1 / E2 / E3 | Exit rules: first licence cancelled / every linked licence cancelled (main) / E2 and the address goes dark |
| Censored | Still open when we stop watching, so we know it survived *at least* that long |
| Censor date | The date a split stops watching; nothing after it is used for that split's labels |
| Person-period table | One row per business per licence-year (the `person_period_*.csv` files) |
| Hazard | The chance of closing in a given year, given it was still open at the start of it |
| cloglog | The link function of the GLM; suited to yearly hazards from an underlying continuous process |
| C-index | Share of business pairs the model ranks correctly by who closes first (0.5 = random, 1 = perfect) |
| Brier score | Mean squared gap between predicted probability and what happened (lower is better) |
| z-score | (value - train mean) / train standard deviation |
| Clustered standard errors | Standard errors that allow businesses in one neighbourhood to be alike |
| Ablation | Adding or removing one group of features to see how much it matters |

# Links {.newpage}

**Project repository**

- Repository: <https://github.com/Burhan3737/food-exit-discrete-time-hazard>
- README: <https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/README.md>
- Decisions: <https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/docs/decisions.md>
- Data dictionary: <https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/docs/data_dictionary.md>
- Features (markdown): <https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/docs/features.md>
- Download manifest: <https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/data/manifest.json>
- Station dates table: <https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/data/reference/ttc_station_dates.csv>

**Code** (all under <https://github.com/Burhan3737/food-exit-discrete-time-hazard/tree/main/data_prep>)

| Step | Script | Test |
|---|---|---|
| Pipeline | [`run_pipeline.py`][runpipe] | |
| Download | [`download.py`][download] | |
| Cleaning, geocoding | [`common.py`][common] | [`test_common.py`][tcommon] |
| F0 | [`f0_openings.py`][f0] | [`test_f0.py`][t0] |
| F1 | [`f1_category.py`][f1] | [`test_f1.py`][t1] |
| F2 | [`f2_operator_history.py`][f2] | [`test_f2.py`][t2] |
| F3 | [`f3_opening_time.py`][f3] | [`test_f3.py`][t3] |
| F4, F5 | [`f4_f5_neighbours.py`][f4] | [`test_f4_f5.py`][t4] |
| F6 | [`f6_same_address.py`][f6] | [`test_f6.py`][t6] |
| F7 | [`f7_region.py`][f7] | [`test_f7.py`][t7] |
| F8 | [`f8_dinesafe.py`][f8] | [`test_f8.py`][t8] |
| F9, F10 | [`f9_f10_census.py`][f9] | [`test_f9_f10_f11.py`][t9] |
| F11 | [`f11_station.py`][f11] | [`test_f9_f10_f11.py`][t9] |
| Training files | [`build_dataset.py`][build] | [`test_build_dataset.py`][tbuild] |
| Feature sets, transforms | [`feature_sets.py`][fsets] | |
| Loader | [`model_data.py`][modeldata] | |

**Data sources**

- D1 Business Licences and Permits: <https://open.toronto.ca/dataset/municipal-licensing-and-standards-business-licences-and-permits/>
- D2 Address Points: <https://open.toronto.ca/dataset/address-points-municipal-toronto-one-address-repository/>
- D3 Neighbourhoods: <https://open.toronto.ca/dataset/neighbourhoods/>
- D4 DineSafe: <https://open.toronto.ca/dataset/dinesafe/>
- D5 Neighbourhood Profiles: <https://open.toronto.ca/dataset/neighbourhood-profiles/>
- D6 TTC Routes and Schedules: <https://open.toronto.ca/dataset/ttc-routes-and-schedules/>
- D7 TTC GTFS, 2017-07-26 capture: <http://web.archive.org/web/20170726120810/http://opendata.toronto.ca/TTC/routes/OpenData_TTC_Schedules.zip>
- D8 TTC official opening dates: <https://www.ttc.ca/transparency-and-accountability/Operating-Statistics/Operating-Statistics---2024/Official-Opening-Dates>
- D8 Spadina extension: <https://www.ttc.ca/en/transparency-and-accountability/Operating-Statistics/operating-statistics---2017/spadina-subway-extension>

**Methods**

- EPSG:2952 map projection: <https://epsg.io/2952>
- statsmodels GLM: <https://www.statsmodels.org/stable/glm.html>

[repo]: https://github.com/Burhan3737/food-exit-discrete-time-hazard
[readme]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/README.md
[dict]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/docs/data_dictionary.md
[decisions]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/docs/decisions.md
[featuresmd]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/docs/features.md
[manifest]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/data/manifest.json
[stationdates]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/data/reference/ttc_station_dates.csv
[tests]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/tree/main/tests
[runpipe]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/run_pipeline.py
[download]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/data_prep/download.py
[common]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/data_prep/common.py
[f0]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/data_prep/f0_openings.py
[f1]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/data_prep/f1_category.py
[f2]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/data_prep/f2_operator_history.py
[f3]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/data_prep/f3_opening_time.py
[f4]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/data_prep/f4_f5_neighbours.py
[f6]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/data_prep/f6_same_address.py
[f7]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/data_prep/f7_region.py
[f8]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/data_prep/f8_dinesafe.py
[f9]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/data_prep/f9_f10_census.py
[f11]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/data_prep/f11_station.py
[build]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/data_prep/build_dataset.py
[fsets]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/data_prep/feature_sets.py
[modeldata]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/data_prep/model_data.py
[tcommon]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/tests/test_common.py
[t0]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/tests/test_f0.py
[t1]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/tests/test_f1.py
[t2]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/tests/test_f2.py
[t3]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/tests/test_f3.py
[t4]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/tests/test_f4_f5.py
[t6]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/tests/test_f6.py
[t7]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/tests/test_f7.py
[t8]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/tests/test_f8.py
[t9]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/tests/test_f9_f10_f11.py
[tbuild]: https://github.com/Burhan3737/food-exit-discrete-time-hazard/blob/main/tests/test_build_dataset.py
[epsg]: https://epsg.io/2952
[sm-glm]: https://www.statsmodels.org/stable/glm.html
[d-lic]: https://open.toronto.ca/dataset/municipal-licensing-and-standards-business-licences-and-permits/
[d-ap]: https://open.toronto.ca/dataset/address-points-municipal-toronto-one-address-repository/
[d-nb]: https://open.toronto.ca/dataset/neighbourhoods/
[d-ds]: https://open.toronto.ca/dataset/dinesafe/
[d-np]: https://open.toronto.ca/dataset/neighbourhood-profiles/
[d-gtfs]: https://open.toronto.ca/dataset/ttc-routes-and-schedules/
[d-gtfs17]: http://web.archive.org/web/20170726120810/http://opendata.toronto.ca/TTC/routes/OpenData_TTC_Schedules.zip
[ttc-dates]: https://www.ttc.ca/transparency-and-accountability/Operating-Statistics/Operating-Statistics---2024/Official-Opening-Dates
[ttc-spadina]: https://www.ttc.ca/en/transparency-and-accountability/Operating-Statistics/operating-statistics---2017/spadina-subway-extension
