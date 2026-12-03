# CLAUDE.md: CP610 project, features F0, F6, F7, F8

This file gives Claude Code the full context for building four feature scripts for a group data-analysis project. Read all of it before writing code.

**You are working inside the project folder `DA-FEATURES`.** It is the project root: every path in this file (`data_prep/`, `data/raw/`, `data/features/`, `tests/`) is relative to `DA-FEATURES/`. Create missing folders. Do not read or write files outside it.

### What to build in this session
1. `data_prep/download.py`: downloads **only** the datasets F0, F6, F7 and F8 need (section 6), and only the relevant file from each.
2. `data_prep/common.py`: shared name and address cleaning (section 7).
3. `data_prep/f0_openings.py` → `data/features/f0_openings.csv` and `data/features/f0_licences.csv` (section 8).
4. `data_prep/f6_same_address.py` → `data/features/f6_same_address.csv` (section 9).
5. `data_prep/f7_region.py` → `data/features/f7_region.csv` (section 10).
6. `data_prep/f8_dinesafe.py` → `data/features/f8_dinesafe.csv` (section 11).
7. `data_prep/combine_f0_f6_f7_f8.py` → `data/features/features_f0_f6_f7_f8.csv` (section 12).
8. `tests/` with one test file per feature, and a `requirements.txt`.

**Who is in scope:** all fixed-location **food businesses** (restaurants, cafés, bars, take-out and retail food: the licence file's food categories, mobile licences removed) whose **opening date is from 2010-01-01 to 2019-12-31**, using licences from **all years** for history (section 2). Every output CSV has one row per such opening.

Run everything end to end, then show the user the row counts, match rates and the open questions you hit.

---

## 1. The project in one paragraph

CP610 Data Analysis (Master of Applied Computing), group project, Urban Computing track.
**Question:** do a few location features improve prediction of when a Toronto food business exits, compared with what we would predict from the business alone?
We turn City of Toronto food-business licences into a list of businesses, label each business-year as "survived" or "exited", build features known on the business's opening day, and fit one discrete-time survival model twice: a **baseline fit** (business details only) and a **full fit** (business details + location). If the full fit predicts better on later openings, location carries information.

**This file covers four features:**

| ID | Feature | Owner |
|---|---|---|
| F0 | Geocoded openings table (shared base for every other feature) | to confirm with the team |
| F6 | Food licences at the same address (plaza / food court) | Abdullah |
| F7 | Region (former municipality, neighbourhood) | Abdullah |
| F8 | Number of inspections before opening (DineSafe) | Abdullah |

Other features (F1–F5, F9–F11) are built by teammates. Do not rebuild them. Their code is probably **not** in `DA-FEATURES`. Where this file says "use F1" or "reuse F9", check `data_prep/` once; if it isn't there, use the default stated here and ask the user to confirm it (section 13).

---

## 2. Years, splits and cut-offs (fixed rules: do not change)

| Opening date | Role |
|---|---|
| before 2010-01-01 | **History only.** Used to (a) tell whether a licence starts a new business or continues an existing one, (b) count neighbours that were open on an opening day, (c) count an owner's earlier licences. Not an opening in the output. |
| 2010-01-01 to 2014-12-31 | `split = "train"` |
| 2015-01-01 to 2015-12-31 | `split = "validate"` |
| 2016-01-01 to 2017-12-31 | `split = "test"` |
| 2018-01-01 to 2019-12-31 | `split = "unused"` (kept so the table matches F9, which builds 2010–2019; the model drops them because their outcomes run into COVID) |
| 2020 onward | not in the output |

- F0 outputs **openings from 2010-01-01 to 2019-12-31**, with the `split` column above.
- F0 must still **read licences from every year** (the file goes back to the 1940s) to build business histories and neighbour counts.
- **Label cut-offs are applied later, in the modelling step, not in F0.** F0 must not drop rows because of them, but must provide the dates that make them possible:
  - Training labels count only exits recorded before **2016-01-01**. Because E2 needs 180 days after a cancellation to look for a successor, a training licence-year counts only if its renewal month + 180 days is before 2016-01-01.
  - Test outcomes are followed to **2019-12-31**.

### Why temporal, and what still counts as leakage
The split is by opening year, never random. A random split would put neighbours from the same street and year in both train and test, so the model would see test answers.
Even with a temporal split, every feature must follow the **AS-OF RULE**:

> Use only information dated **before** the opening date `d`. A licence counts as "open" on date `d` if `Issued < d` and (`Cancel Date` is blank or `Cancel Date > d`).

Never use: a neighbour's later outcome, inspections on or after `d`, today's boundaries for things that changed (e.g. BIAs), or a census taken after `d`.
Every feature script must include a test that proves no input is dated on or after the opening date.

---

## 3. Key ideas you need

### Licence vs business
The licence file lists **licences**, not businesses. One restaurant can hold several licences over time (new owner, paperwork). In an earlier check, about 58% of cancelled food licences were followed by another food licence at the same address within 180 days. So a cancelled licence often does **not** mean the business closed.

### Exit rules
For each cancelled licence `L`, look at other **food** licences at the **same address key** issued from **30 days before to 180 days after** `L`'s cancel date (window start and end are parameters).

| Rule | Exit when... |
|---|---|
| E1 | `L` was cancelled. Nothing else. |
| **E2 (main)** | `L` was cancelled and **no** licence in the window has the **same cleaned operating name or the same cleaned client (owner) name**. |
| E3 | `L` was cancelled and **no food licence at all** is in the window. |

Under E2, a "not exit" means the business continued: `L` and its successor are **one business** and share one `business_id`.

Worked example (812 Danforth Ave):

| Licence | Name | Owner | Issued | Cancelled |
|---|---|---|---|---|
| L1 | Café Roma | M. Rossi | 2014-01 | 2016-04 |
| L2 | Café Roma | 2468 Ontario Inc | 2016-05 | 2018-03 |
| L3 | Sushi Go | K. Tanaka | 2018-07 | (blank) |

- L1: L2 has the same name inside the window, so E2 says not an exit. L1 + L2 = one business.
- L2: L3 has a different name and owner, so E2 says exit.
- Result: Café Roma, opened 2014-01, exited 2018-03. Sushi Go is a new business opened 2018-07, still open.

**The E2 settings were meant to be frozen by the team after a manual check of ~200 cases (guide Step 4, frozen Nov 8).** Before coding, ask the user for the frozen settings: window (default 30 days before / 180 days after), name matching (exact on cleaned names, or close match with a threshold). Make them parameters at the top of the script. Never change them to get better model results.

### Opening, exit year, still open
- **Opening date** = the `Issued` date of the **first** licence in the business's chain. A licence whose business started earlier is not an opening.
- **Exit year** (Toronto records cancellations when a yearly renewal is missed, so cancellations pile up at ~15–18, 27–30 months):
  `exit_year = ceil((exit_date - opening_date - 6 months) / 1 year)`, minimum 1.
  Café Roma: (2018-03 - 2014-01 - 6 mo) ≈ 3.7, so exit year 4.
- **Still open:** businesses with no exit are kept and marked survived so far (never dropped). If the last cancellation is less than 180 days before the data snapshot date, treat the business as still open (we can't yet see whether a successor appears).

---

## 4. Repo conventions

```
DA-FEATURES/
├── CLAUDE.md
├── requirements.txt
├── data_prep/            download.py, common.py, f0/f6/f7/f8 scripts, combine script
├── data/
│   ├── raw/<dataset>/    raw downloads (git-ignored, never committed)
│   ├── features/         output CSVs and reports (git-ignored)
│   └── manifest.json     downloaded files, links, download date (= snapshot date)
└── tests/                pytest tests, one file per feature
```
Add a `.gitignore` with `data/raw/` and `data/features/` if the folder is a git repo.

- **Coordinate system:** EPSG:2952 (NAD83 / Ontario MTM zone 10, metres) for all distances. Keep WGS84 lat/lon as extra columns.
- **Random seed:** 610 everywhere.
- **Hand-over format:** one CSV per feature, one row per opening, keyed by `licence_no` + `opening_date`, column names exactly as specified below.
- **Privacy:** owner (client) names may be used for matching only. Never print them in logs or reports, never commit them. Outputs live in git-ignored folders.
- **Packages** (match the repo's `requirements.txt` if it exists): pandas, numpy, geopandas, shapely, pyproj, rapidfuzz, pytest, requests.
- Put shared cleaning functions (names, addresses) in `data_prep/common.py` so F0, F6 and F8 clean text the same way. If a teammate's `common.py` or F9 code already has address cleaning, **reuse it**: all features must use the same coordinates.

---

## 5. How to work (rules for Claude Code)

1. **Look before you code.** For every raw file, print the column names, dtypes, row count and 5 sample rows first. Column names below marked *(check)* come from secondary sources and may differ in spelling or case. Never invent a column name.
2. **Ask, don't guess, on anything marked DECIDE** (section 13). Stop and ask the user. Ask all of section 13's questions together at the start, so the user answers once.
3. **No download script or teammate code exists yet** in `DA-FEATURES`. Write the download script (section 6). If F1 or F9 code turns up, reuse it.
4. **Write tests** (pytest) for each feature, including the as-of test.
5. **Write a short report** for each script to `data/features/<feature>_report.txt`: row counts, match rates, missing values, value distributions.
6. Run scripts in order: download → F0 → F6, F7, F8 → combine.

---

## 6. Datasets and downloading

All City of Toronto data is under the Open Government Licence – Toronto.

### Write `data_prep/download.py` (it does not exist yet)
The team has no download script yet. For now it downloads **only the datasets F0, F6, F7 and F8 need** (below). Teammates can extend it later for their own features.

**Only download the relevant file from each dataset.** Most City datasets offer several files (different formats, years, coordinate systems, old and new versions). Take only the one(s) listed here. If you are unsure which file matches, print the resource list and ask the user; do not download extras "just in case".

**How it should work:**
- Use the City's CKAN API. For each slug, call `https://ckan0.cf.opendata.inter.prod-toronto.ca/api/3/action/package_show?id=<slug>`, list `result.resources` (name, format, url, last_modified), pick the file(s) in the table below and save to `data/raw/<folder>/`.
- On the first run, print each dataset's resource list and confirm the picks with the user where the table says "ask". Then hard-code the chosen resource names so later runs are repeatable.
- Re-runnable: skip files that already exist unless `--force`. Support `--only <folder>`.
- Retry failed downloads (3 tries), stream large files to disk, check the file is not empty.
- Write `data/manifest.json`: for each file record dataset name, source URL, resource name, local path, size in bytes, SHA-256 and download date. The run date is the **snapshot date** (`SNAPSHOT_DATE`), used for the "still open" rule. Every later script reads `SNAPSHOT_DATE` from the manifest.
- Print a final summary: files downloaded, skipped, failed.
- Do not download any other dataset, and do not use mirrors or third-party copies of City data.

| # | Dataset | CKAN slug | Take only | Save to | Used by |
|---|---|---|---|---|---|
| 1 | Business Licences and Permits | `municipal-licensing-and-standards-business-licences-and-permits` | the main licence CSV (all licences) + the small readme (data dictionary) | `data/raw/business_licences/` | F0, F6 |
| 2 | Address Points (Municipal) – Toronto One Address Repository | `address-points-municipal-toronto-one-address-repository` | **one** file: the CSV in WGS84 (EPSG:4326) if offered, else GeoJSON in 4326 (ask if unclear) + the feature-codes readme | `data/raw/address_points/` | F0, F7, F8 |
| 3 | Neighbourhoods | `neighbourhoods` | **only the historical 140-neighbourhood** boundary file, in WGS84 (4326). Not the current 158 file (ask if unclear) | `data/raw/neighbourhoods_140/` | F7 |
| 4 | DineSafe (current) | `dinesafe` | the current inspections CSV | `data/raw/dinesafe/` | F8, F0 fallback |
| 5 | DineSafe historical 2001–2023 | `dinesafe` | the historical inspection file(s) covering 2001–2023 (ask: may be one zip or yearly files; take only one format) | `data/raw/dinesafe/historical/` | F8 |

### Known columns

**Business Licences** (confirmed from a real download):
`_id, Category, Licence No., Operating Name, Issued, Client Name, Business Phone, Business Phone Ext., Licence Address Line 1, Licence Address Line 2, Licence Address Line 3, Ward, Conditions, Free Form Conditions Line 1, Free Form Conditions Line 2, Plate No., Endorsements, Cancel Date, Last Record Update`
- `Licence Address Line 1` looks like `35 OAK ST, #304` (unit after `, #`). Line 2 is city + province (`TORONTO, ON`), Line 3 the postal code. `Ward` is numeric (e.g. `5.0`).
- No coordinates, no status or reason field.
- Food categories seen in an Oct 2026 download: `EATING OR DRINKING ESTABLISHMENT` (36,675 rows), `TAKE-OUT OR RETAIL FOOD ESTABLISHMENT` (26,323), `EXPANDED EATING/DRINKING ESTABLISHMENT` (395, new since 2025). Teammates' sheet also mentions `EATING ESTABLISHMENT` and `RETAIL STORE (FOOD)`. **Print the distinct categories and use F1's mapping** (DECIDE if F1 doesn't exist).
- Data issues: about 12 rows have `Cancel Date` before `Issued`, and a few have future dates. Drop them and log the count.

**Address Points** *(check: likely uppercase)*: `ADDRESS_POINT_ID`, `ADDRESS_FULL` (e.g. `2379 Dundas St W`), `ADDRESS_NUMBER`, `LINEAR_NAME_FULL`, `LO_NUM`, `HI_NUM`, `MUNICIPALITY_NAME` (pre-1998 former municipality: Toronto, East York, Etobicoke, North York, Scarborough, York), `WARD_NAME`, plus point geometry or latitude/longitude. About 525,000 points.

**Neighbourhoods (140 model)** *(check)*: `AREA_ID`, `AREA_SHORT_CODE`, `AREA_LONG_CODE`, `AREA_NAME`, `AREA_DESC`, `CLASSIFICATION`, polygon geometry. Confirm there are exactly **140** polygons.

**DineSafe current** *(check)*: `_id, Rec #, Establishment ID, Inspection ID, Establishment Name, Establishment Type, Establishment Address, Establishment Status, Min. Inspections Per Year, Infraction Details, Inspection Date, Severity, Action, Outcome, Amount Fined, Latitude, Longitude`.
One row per **infraction**, so one inspection can repeat on many rows.
**DineSafe historical 2001–2023:** format and columns unknown (may be yearly files, possibly XML). Inspect and map each to the columns above.

---

## 7. Shared cleaning (`data_prep/common.py`)

**`clean_name(s)`** (operating and client names):
uppercase → strip accents (É→E) → replace `&` with `AND` → remove punctuation → remove legal suffixes as whole words (`INC, INCORPORATED, LTD, LIMITED, CORP, CORPORATION, CO, COMPANY`) → collapse spaces.
Example: `"Café Roma Inc."` → `"CAFE ROMA"`.

**`clean_address(s)`** (licence and DineSafe addresses; apply the same to Address Points `ADDRESS_FULL` before joining):
1. uppercase, strip
2. remove the unit part: anything from `, #`, and words `UNIT`, `SUITE`, `STE`, `APT`, `#` followed by a token
3. remove punctuation (`.` `,`)
4. standardize suffixes and directions to the Address Points style: `STREET→ST, AVENUE→AVE, ROAD→RD, DRIVE→DR, BOULEVARD→BLVD, CRESCENT→CRES, COURT→CRT, PLACE→PL, CIRCLE/CIR→CRCL, TRAIL→TRL, WEST→W, EAST→E, NORTH→N, SOUTH→S`. Check the Address Points file for its exact suffix forms and match them.
5. collapse spaces

Examples: `"123 Queen St W Unit 2"`, `"123 QUEEN STREET WEST"`, `"123 Queen St. W., #5"` → all `"123 QUEEN ST W"`.

If F9's code already defines these rules, import them instead.

---

## 8. F0: geocoded openings table

**What it is:** the master list of food businesses opened 2010–2019, one row per opening, with location. Every other feature starts from it.

**Script:** `data_prep/f0_openings.py`
**Outputs:**
- `data/features/f0_openings.csv`: one row per opening (2010–2019)
- `data/features/f0_licences.csv`: one row per **food licence of any year**, with its `business_id` and `building_key` (F6 needs this to count neighbours)

### Steps
1. **Load** the licence file. Parse `Issued` and `Cancel Date` as dates. Drop bad rows (cancel before issue, future dates) and log the count.
2. **Keep food licences** using the F1 category mapping (or DECIDE). **Remove mobile licences** (food trucks, refreshment vehicles, no fixed address). DECIDE how F1 identifies them (e.g. `Endorsements` text, address outside Toronto).
3. **Clean** `Operating Name` and `Client Name` with `clean_name`, and `Licence Address Line 1` with `clean_address` → `address_clean`.
4. **Geocode every food licence** (all years, not just openings), reusing F9's method if present:
   a. join `address_clean` to cleaned Address Points `ADDRESS_FULL`
   b. if the address exists in 2+ wards, keep the Address Point whose ward matches the licence `Ward`
   c. fallback 1: drop a letter or range from the house number (`325B` → `325`, `1060-62` → `1060`)
   d. fallback 2: nearest house number on the same street and same side (same odd/even), within ±20
   e. fallback 3 (only if F8's DineSafe data is available): DineSafe coordinates for the same cleaned address
   Record `geocode_method` ∈ {`exact`, `ward_tiebreak`, `number_fix`, `nearest_number`, `dinesafe`, `unmatched`} and `matched_exact` (1 only for `exact`/`ward_tiebreak`).
   Convert to EPSG:2952 → `x_2952`, `y_2952`; keep `lat`, `lon`.
5. **Building key:** `building_key = "AP" + ADDRESS_POINT_ID` if matched to an Address Point, else `"TXT:" + address_clean`.
6. **Link licences into businesses (E2):**
   - For each cancelled licence `L`, find candidate successors: other food licences with the **same address key** (use `building_key`), `Issued` between `Cancel Date − 30 days` and `Cancel Date + 180 days`.
   - `L` continues if any candidate has the same `operating_name_clean` **or** the same `client_name_clean` (or a close match, per the frozen setting). Link `L` → the earliest such successor.
   - Group linked licences into chains (union-find). Each chain = one business → `business_id`.
   - If a licence has two possible predecessors or successors, link the closest in time and log the case.
7. **Business dates:**
   - `opening_date` = earliest `Issued` in the chain; `licence_no` = that first licence's number.
   - `n_licences` = licences in the chain.
   - `last_cancel_date` = the last licence's `Cancel Date` (blank if still open).
   - `e2_exit` = 1 if the last licence is cancelled, has no E2 successor, and `last_cancel_date` ≤ `SNAPSHOT_DATE − 180 days`; else 0.
   - `exit_date` = `last_cancel_date` if `e2_exit` = 1.
   - `exit_year` = formula in section 3 (blank if no exit).
   - Also flag `e1_exit_last` and `e3_exit_last` for the last licence (E1/E3 rules on the same licence) as a convenience for sensitivity checks. Full sensitivity rebuilds (other windows, close name matching) belong to the teammate doing guide step 9e: keep the window and name-matching settings as parameters so the script can be re-run.
8. **Filter and split:** keep businesses with `opening_date` from 2010-01-01 to 2019-12-31 in `f0_openings.csv`; add `split` per section 2.
9. **Columns of `f0_openings.csv`:**
   `licence_no, opening_date, business_id, split, category, address_clean, address_point_id, building_key, x_2952, y_2952, lat, lon, ward, geocode_method, matched_exact, n_licences, last_cancel_date, e2_exit, exit_date, exit_year, e1_exit_last, e3_exit_last`
   (No owner names in this file.)
10. **Columns of `f0_licences.csv`:**
   `licence_no, business_id, category, issued, cancel_date, address_clean, address_point_id, building_key, x_2952, y_2952, geocode_method`

### Checks and tests
- `licence_no + opening_date` is unique in `f0_openings.csv`.
- Every licence in `f0_licences.csv` has exactly one `business_id`.
- No opening's `business_id` contains a licence issued before 2010 (if it does, the business started before 2010 and is not an opening).
- Openings per year (expected roughly 2,300–2,700 for normal years; the proposal counted 24,559 openings for 2010–19).
- Geocode match rate overall and by year and ward. The team's first pass matched about 92.5–93.2%, with a target of ~97% after fallbacks. Report whether unmatched addresses cluster in some area or years.
- Share of cancelled licences with any food licence at the same address within the window (earlier check: ~58%) and with the same name (~20%).
- Reproduce the Café Roma example on synthetic data in a test.

---

## 9. F6: food licences at the same address (plaza / food court)

**What it is:** on the day a business opened, how many **other** food businesses were already open in the **same building**. A high number means a plaza, mall or food court. These are counted separately from street neighbours (F4, F5 exclude the same building key).

**Script:** `data_prep/f6_same_address.py`
**Inputs:** `f0_openings.csv`, `f0_licences.csv`, F1 category mapping.
**Output:** `data/features/f6_same_address.csv`

### Steps
1. For each opening (date `d`, `building_key`, `business_id`, `category`), take all licences in `f0_licences.csv` with the same `building_key`.
2. Keep licences **open on `d`**: `issued < d` and (`cancel_date` blank or `cancel_date > d`).
3. Drop licences with the same `business_id` (the business's own licences).
4. Count **distinct businesses** (not licences) left:
   - `n_food_same_addr`: all of them
   - `n_same_type_same_addr`: those whose category (via F1) equals the opening's category
   - `shared_addr`: 1 if `n_food_same_addr` ≥ 1, else 0
5. Output: `licence_no, opening_date, n_food_same_addr, n_same_type_same_addr, shared_addr`

**Example:** Sushi Go opens 2014-03-01 at a plaza. Pizza Hub (issued 2010, not cancelled) counts. Thai Box (2012–2015) counts. Burger Bay (cancelled 2013-12) does not. Taco Stop (issued 2014-05) does not. Result: `n_food_same_addr = 2`.

### Tests and checks
- **As-of test:** no counted licence has `issued >= d`, and none has `cancel_date <= d`.
- No counted licence shares the opening's `business_id`.
- One row per opening, same row count as F0.
- Report the distribution (most will be 0). One address had ~197 food licences over time (successive tenants), so expect a long tail. List the top 10 building keys by count for a manual look.

### Notes
- Cancel dates come ~2 months after real closures, so a few counted neighbours had already closed.
- Unmatched addresses use a text key, so typos (`QUENN ST`) won't match.
- DECIDE: malls with several street numbers get several keys. Accept, or group by building.
- DECIDE: raw count or capped/log version for the model (keep the raw count in the CSV either way).

---

## 10. F7: region (former municipality, neighbourhood)

**What it is:** where in Toronto the business is: (1) former municipality, for core vs suburbs, and (2) neighbourhood in the 140 model, used to join census features (F9, F10) and to cluster standard errors.

**Script:** `data_prep/f7_region.py`
**Inputs:** `f0_openings.csv`, Address Points, Neighbourhoods (140 model).
**Output:** `data/features/f7_region.csv`

### Steps
1. For openings with an `address_point_id`, copy `MUNICIPALITY_NAME` *(check)* from Address Points.
2. For openings without one (DineSafe backup or unmatched with coordinates), take the municipality of the **nearest Address Point within 50 m** and flag it. If no coordinates, leave blank.
3. Tidy to exactly six values: `Toronto, East York, Etobicoke, North York, Scarborough, York` → `former_municipality`.
4. `is_core` = 1 if `former_municipality == "Toronto"`, else 0.
5. Load the 140 neighbourhood polygons; confirm 140 rows; reproject to EPSG:2952.
6. Spatial join each opening point (`within`). If a point falls in no polygon (shoreline, boundary), assign the nearest polygon within 100 m and flag it. Beyond 100 m, leave blank.
7. `nbhd140_id` = `AREA_SHORT_CODE`; `nbhd140_name` = `AREA_NAME`. Store `nbhd140_id` as a plain integer (1–140, no leading zeros) and note the original format in the report. Teammates' F9/F10 join census data (Neighbourhood Profiles, not downloaded here) on this number.
8. `region_flag` ∈ {`exact`, `nearest_point`, `nearest_polygon`, `no_coords`}.
9. Output: `licence_no, opening_date, former_municipality, is_core, nbhd140_id, nbhd140_name, region_flag`

### Checks
- Count openings per former municipality for 2010–2019. The proposal's first-pass numbers were Toronto 12,135; Scarborough 3,807; North York 3,546; Etobicoke 1,974; York 856; East York 581. Expect close, not identical.
- No opening without coordinates gets a label.
- If F9 already produced `nbhd_id` for the same licences, compare: they must agree.

### Notes
- Geography is fixed, so there is no timing (leakage) risk.
- Use the 140 model, not 158: the 2006/2011/2016 Neighbourhood Profiles use 140.
- York and East York are small: results there are exploratory.

---

## 11. F8: DineSafe inspections before opening

**What it is:** whether, and how often, Toronto Public Health inspected a food premises **at this building before the business opened**. It describes the history of the unit (established food site vs new one), **not** the new business's food safety.

**Script:** `data_prep/f8_dinesafe.py`
**Inputs:** DineSafe current + historical 2001–2023, `f0_openings.csv`, Address Points (for matching).
**Output:** `data/features/f8_dinesafe.csv` and `data/features/f8_survivor_check.txt`

### Important background
The project guide found that DineSafe keeps mostly businesses that are still open: only **3.3%** of licences cancelled within two years match a DineSafe record, vs **60.7%** of active ones. So DineSafe **cannot confirm closures**, and the guide leaves it out of the main model. F8 is therefore a **sensitivity feature**: build it, but the team decides whether it enters any model (DECIDE).

### Steps
1. Load and stack the historical files and the current file into one table with columns: `establishment_id, inspection_id, name, address, inspection_date, lat, lon`. Log rows per source file.
2. Keep **one row per inspection**: deduplicate on `inspection_id`; if missing, on `establishment_id + inspection_date`.
3. Clean `address` with `clean_address` and match to Address Points the same way as F0 step 4 → `building_key`.
4. Match to openings:
   - first by `building_key`
   - if the DineSafe address didn't match an Address Point, by coordinates: the inspection's point within **25 m** of the opening point (EPSG:2952)
5. For each opening with date `d`, count inspections at that building with `inspection_date < d`:
   - `n_insp_prior3y`: in the 3 years before `d` (the sheet's version)
   - `n_insp_prior5y`: in the 5 years before `d`
   - `any_insp_prior`: 1 if any inspection before `d` (any year from 2001), else 0
   - `dinesafe_matched`: 1 if the building appears in DineSafe at all, else 0
6. Output: `licence_no, opening_date, n_insp_prior3y, n_insp_prior5y, any_insp_prior, dinesafe_matched`
7. **Survivor check** (write to `f8_survivor_check.txt`): share of licences cancelled within 2 years of issue that match any DineSafe record, vs share of licences still active. Compare with the guide's 3.3% vs 60.7%.

### Tests and notes
- **As-of test:** every counted `inspection_date` is before the opening date.
- Never count the business's own inspections (they happen after opening).
- A count of 0 can mean "not in DineSafe" (closed businesses have mostly vanished from it), not "never inspected". That's why `dinesafe_matched` is kept.
- Do **not** use `Min. Inspections Per Year`: it is a risk category, not a count of inspections done.
- DineSafe has no licence number: matching is by address and location only.
- DineSafe history starts in 2001, so every 2010+ opening has at least 9 years of possible history.

---

## 12. Final step: combine

Script `data_prep/combine_f0_f6_f7_f8.py`:
- Left-join F6, F7, F8 onto `f0_openings.csv` by `licence_no + opening_date`.
- Assert the row count equals F0's and no key is duplicated.
- Write `data/features/features_f0_f6_f7_f8.csv`.
- Print a summary: rows per split, missing values per column.

---

## 13. Open decisions: ask the user before building

| # | Decision | Default to propose |
|---|---|---|
| D1 | Frozen E2 settings: window and name matching | 30 days before / 180 days after; exact match on cleaned names |
| D2 | Which categories count as food, and the category mapping (F1) | Use F1's file; otherwise `EATING OR DRINKING ESTABLISHMENT` + `TAKE-OUT OR RETAIL FOOD ESTABLISHMENT` (and their older names) |
| D3 | How to identify and remove mobile licences | Follow F1 |
| D4 | Has a teammate already built parts of F0 (e.g. F9's geocoding)? If yes, the user will provide the code | Build it here |
| D5 | F6: group malls with several street numbers? | No (accept split keys) |
| D6 | F6: raw or capped count in the model | Keep raw in CSV; decide at modelling |
| D7 | F8: which window enters the model, if any | `any_insp_prior` as sensitivity feature only |
| D8 | Data snapshot | The date `download.py` runs (recorded in `data/manifest.json`). The team's earlier numbers came from a 2026-11-05 snapshot, so small differences are expected |

---

## 14. Known numbers (for sanity checks)

- Licence file: ~160,000 licences in total; ~63,000 food licences (all years).
- Cancellations of food licences run steadily at ~2,200–3,000 per year from 2006. If older years look much lower, history may be incomplete: report it.
- Food licences issued fell to ~1,400 (2020) and ~1,550 (2021) from ~2,400 in normal years (COVID).
- Cancellation spikes at ~14, 27 and 39 months after issue (renewal cycle).
- 2010–19 openings (proposal, earlier definition): 24,559; 14.8% chains; 30.2% by an operator with an earlier food licence.
