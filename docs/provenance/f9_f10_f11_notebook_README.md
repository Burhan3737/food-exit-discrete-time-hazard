# Step 1: feature extraction, F9 / F10 / F11

| File | What |
|---|---|
| `F9_F10_F11_features.ipynb` | The notebook. Loads the datasets, builds the three features with checks, and saves the output. Run it from this folder, top to bottom; about 5 minutes. |
| `output/features_F9_F10_F11.csv` | The result: 24,564 rows, one per food licence issued 2010–2019. Git-ignored; re-create it by running the notebook. |

Re-run headless: `cd projectImplementation/01_feature_extraction_F9_F10_F11` then
`../../.venv/Scripts/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 F9_F10_F11_features.ipynb`.

## The ID

`licence_no` is unique among food licences, so it is the key. `opening_date` (= `Issued`) sits next to it, as the hand-over format asks.
The table covers **every** food licence issued 2010–2019, a superset of F0's openings, so F0 can join it on `licence_no`.

## The features

| ID | Column(s) | Built from | As-of rule |
|---|---|---|---|
| F9 | `pop_density` | Census population ÷ land area of the 140-model neighbourhood | Last census whose Census Day (2006-05-16, 2011-05-10, 2016-05-10) is before the opening |
| F10 | `income_rank` (1–140), `income_pctile`, `renter_share` | Median household total income estimated from the income brackets, ranked within the census year; renter households ÷ all households | Same census rule |
| F11 | `dist_station_m`, `log_dist_station`, `station_within_500m`, `nearest_station` | Straight-line distance to the nearest subway/RT station carrying passengers on the opening date | Spadina extension from 2017-12-17; Scarborough RT until 2023-07-24 |

## Results (2026-11-16, data snapshot 2026-11-05)

- **Geocoding** (provisional F0):
  - exact 94.1%, number cleaned 1.9%, nearest house number 3.0%, **unmatched 1.0%**.
  - The miss rate is flat across years (0.7–1.3%).
  - 99.9% of the points lie in the licence's own ward.
- **Neighbourhood:** every geocoded licence is inside one of the 140 polygons, and all 140 are used.
- **Census years:** 2006 is used for 3,615 licences, 2011 for 12,399 and 2016 for 8,550.
- **F9:**
  - Population sums match the City totals (exactly in 2011 and 2016; 2006 is 0.07% short).
  - Our 2016 density matches the published 2016 density to within 0.5 people/km².
- **F10:**
  - The interpolated City medians are within 0.5% of the published ones (2006: 53,083 vs 52,833; 2011: 58,489 vs 58,381; 2016: 65,945 vs 65,829).
  - In 2011, our estimates rank the neighbourhoods almost exactly as the NHS medians do (Spearman 0.997).
  - Ranks are stable but not frozen between censuses (0.92–0.97).
- **F11:**
  - Median distance 1,165 m; 31% of licences are within 500 m of a station.
  - Former City of Toronto median 534 m vs Etobicoke 4,324 m.
  - Near York University, the distance drops from about 4.1 km before 2017-12-17 to about 0.4 km after.
- **Leakage tests pass:** no census after the opening, and no station that was not yet open (or already closed).
- **Correlations (Spearman):**
  - Density vs renter share is 0.69, and income vs renter share is −0.62.
  - Keep that in mind if all three go into one model.

## What the data changed in the plan's assumptions

1. **Land area is in every census.** The 2011 *density* row is blank, but the *land area* row is filled in all years, so the polygons aren't needed (they're only a check).
   - Three 2006 land areas are wrong: University 0.64 vs 1.41 km², #85 South Parkdale 1.36 vs 2.28, #130 7.19 vs 9.39. The boundaries never changed, so the 2016 land area is used for every year.
2. **One income method for all years.** In 2016, "Average after-tax income" is corrupt (e.g. 427,037 for Agincourt North) and the medians are blank.
   - Every year therefore uses medians interpolated from the brackets, instead of mixing NHS medians, averages and brackets.
   - Four 2016 bracket rows sit out of order in the file (`_id` 1022, 1029, 1036, 269), and `_id` 1053 is a subtotal. Both are handled by an explicit, checked `_id` list.
3. **No hand-typed SRT coordinates.** The Internet Archive holds the City's own GTFS feed from 2017-07-26, which still has Line 3 and is exactly the 2010 – Dec 2017 network. It is saved to `data/raw/ttc_gtfs_2017/` (SHA-256 checked) and the notebook downloads it if it is missing.
4. **Duplicate addresses.** 1,733 addresses exist in more than one ward (e.g. two `54 CHURCH ST`, 13 km apart). Averaging them put licences in the lake, so the lookup uses the licence's ward.
5. **`licence_no` alone is a valid ID.**

## Open decisions for the team

- **Census rule:** Census Day (used) or release date (stricter: 2016 income came out in 2017). The switch is `census_year_for` in §4.
- **F0 handover:** when F0 exists, replace §2 with F0's `lat`/`lon`. The feature code after §2 needs only `licence_no`, `opening_date`, `lat`, `lon`.
- **Modelling:** standardise and log-transform using the training cohorts only; that is not done here.
- **Lines 5 and 6:** excluded. They only matter if post-2025 cohorts are ever added.
