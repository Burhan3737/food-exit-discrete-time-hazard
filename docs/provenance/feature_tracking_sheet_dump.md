#### SHEET Features 39x8
CP610 project: feature build sheet (one row = one feature; one owner per row) ||  ||  ||  ||  ||  ||  || 
---
HOW TO USE: put your name in Owner (yellow) and keep Status current. Everything else is the spec: read 'How to build' and 'No-leakage rule' before you start. ||  ||  ||  ||  ||  ||  || 
---
AS-OF RULE (applies to every feature): use only information dated BEFORE the opening date. A licence counts as 'open' on date d if Issued < d and (Cancel Date is blank or Cancel Date > d). ||  ||  ||  ||  ||  ||  || 
---
HAND-OVER FORMAT: one file per feature, one row per opening, keyed by licence_no + opening_date, columns named as in 'Output column(s)'. Script goes in data_prep/, output in data/features/ (git-ignored). ||  ||  ||  ||  ||  ||  || 
---
Numbers quoted below come from the 2026-11-05 data snapshot. Anything marked DECIDE needs a team decision before building. ||  ||  ||  ||  ||  ||  || 
---
ID || Feature || Owner || Status || What it means || Dataset(s) || How to build it (steps) || Notes
---
F0 || Geocoded openings table (shared base) ||  || Not started ||  ||  ||  || 
---
F1 || Food category (+ remove mobile) ||  || Not started ||  ||  ||  || 
---
F2 || Previous cancellations of the operator (verify) ||  || Not started ||  ||  ||  || 
---
F3 || Opening season || Sakina || Done || Calendar season in which the business opening date falls. || • F0 business openings table
  • licence_no
  • opening_date
• Business Licences and Permits
  • Issued || Steps:
• For each F0 opening, use its opening_date.
• Map months: Dec-Feb Winter; Mar-May Spring; Jun-Aug Summer; Sep-Nov Fall.

Output column:
• opening_season

Validation:
• One row per opening, keyed by licence_no + opening_date; check the month-to-season mapping. || Candidate control; predictive value has not been tested. The earliest valid Issued date in a linked licence history is only a proxy for the true business opening date. January 1 issue dates were rare in 2006–2017 (0–0.2% per year).
---
F4 || Same-type food businesses (0-100 m, 100-250 m, 250-500 m) || Sakina || Done || Number of other distinct EATING ESTABLISHMENT businesses near the opening, counted in separate distance bands. Same-building exposure is counted in F6. || • F0 business openings table
  • licence_no
  • opening_date
  • business_id (to count each business once)
  • address_point_id and geometry or x_2952, y_2952
  • building_key
• Business Licences and Permits
  • Category
  • Licence No.
  • Issued
  • Cancel Date
  • Licence Address Line 1
• F1 category mapping
• Address Points
  • ADDRESS_POINT_ID
  • ADDRESS_FULL
  • geometry || Steps:
• Use F0 coordinates in EPSG:2952 and the F1 category mapping.
• Count distinct other EATING ESTABLISHMENT businesses; exclude the focal business and same-building key (counted in F6).
• Use non-overlapping bands: 0 < distance ≤ 100 m; 100 < distance ≤ 250 m; 250 < distance ≤ 500 m.
• Count a licence as open on date d if Issued < d and Cancel Date is blank or Cancel Date > d.

Output columns:
• n_same_cat_0_100m
• n_same_cat_100_250m
• n_same_cat_250_500m

Validation:
• Check no focal, duplicate, or same-building business is counted; flag unmatched addresses. || “Same-category” is more accurate than “same-type”; the licence data does not reliably distinguish restaurant from take-out. Deduplicate linked licences so each business is counted once. The first-pass address text match covered 92.5% of licence rows, but this is not yet a verified coordinate join; flag unmatched addresses. The cancellation-date rule reconstructs historical status using final records, and cancellations may lag actual closure. Cancel Date > d uses the final cancellation date to reconstruct earlier status; cancellations may lag actual closure. Treat counts as retrospective estimates.
---
F5 || Other-type food businesses (0-250 m) || Sakina || Needs decision || Number of nearby retail-food businesses as a rough measure of food-related local context, not a direct count of restaurant competitors || • F0 business openings table
  • licence_no
  • opening_date
  • business_id (to count each business once)
  • address_point_id and geometry or x_2952, y_2952
  • building_key
• Business Licences and Permits
  • Category
  • Licence No.
  • Issued
  • Cancel Date
  • Licence Address Line 1
• F1 category mapping
• Address Points
  • ADDRESS_POINT_ID
  • ADDRESS_FULL
  • geometry || Steps:
• DECIDE whether to include. If retained, count distinct RETAIL STORE (FOOD) businesses within 250 m using F0 coordinates in EPSG:2952.
• Exclude the focal business and same-building key (counted in F6).
• Use the F4 open-licence rule.

Output column:
• n_retail_food_0_250m

Validation:
• Check no focal or duplicate business is counted; flag unmatched addresses. || DECIDE whether to retain. RETAIL STORE (FOOD) is a mixed category, and licence notes do not provide a reliable restaurant/take-out split. If retained, describe this as a context proxy; do not call it an “other restaurant type” or direct-competition feature.
---
F6 || Food licences at the same address (plaza / food court) || Abdullah || Done || • Number of other food businesses already open in the same building on the day this business opened.
• A high number indicates a plaza, mall, or food court. || • Business Licences and Permits: Category, Licence No., Issued, Cancel Date, Licence Address Line 1
• F0 geocoded openings table: the address key (address_point_id, or cleaned address when unmatched)
• F1: food category, with mobile licences removed || Steps:
• Assign an address key to every food licence so licences in the same building share one label (use address_point_id from F0 where matched).
• Where unmatched, clean Licence Address Line 1: uppercase, remove punctuation/unit numbers, and standardize street suffixes (e.g., STREET to ST, WEST to W). Example: “123 Queen St W Unit 2” and “123 QUEEN STREET WEST” both become “123 QUEEN ST W”.
• For each opening, identify other food licences with the same address key.
• Retain only licences open on the opening date: Issued before opening date, and Cancel Date is blank or after opening date. Example: for an opening on 1 Mar 2014, a licence issued in May 2014 is not counted, even if in the building today.
• Exclude the business’s own other licences (earlier or later licences under the E2 rule).

Output columns:
• n_food_same_addr: other food licences open in the building
• n_same_type_same_addr: of those, the ones with the same Category
• shared_addr: 1 if n_food_same_addr is 1 or more, otherwise 0

Validation:
• Add a test to verify no counted licence has Issued on or after the opening date. || • No-leakage rule: only licences issued before the opening date are counted.
• F4 and F5 must leave out licences with the same key, so nothing is counted twice.
• Cancel dates come about two months after the real closure, so a few counted neighbours had already closed.
• Typos in addresses (for example “QUENN ST”) won’t match and stay uncounted.
• DECIDE: A mall with several street numbers gets several keys, so its tenants are split. Accept that, or group by building.
• DECIDE: Use the raw count or a capped version, because a few food courts have very large counts.
---
F7 || Region (former municipality, neighbourhood) || Abdullah || Done || • Where in Toronto the business is located.
• Provides two labels: former municipality (Toronto, Etobicoke, North York, Scarborough, York, East York) and neighbourhood (140-neighbourhood model). || • Address Points: address_point_id, municipality_name, latitude and longitude
• Neighbourhoods (140 model, historical): AREA_SHORT_CODE, AREA_NAME, and the polygon shape
• F0 geocoded openings table || Steps:
• Take each opening from F0 with its coordinates and matched address_point_id.
• Copy municipality_name from the matched Address Point. Tidy it to six values.
• Make is_core: 1 if the municipality is Toronto, 0 for the other five.
• Load the 140 neighbourhood polygons and put them in the same coordinate system as the points.
• Find which polygon each opening falls inside (a spatial join). If a point falls just outside all polygons, use the nearest one and flag it.

Output columns:
• former_municipality
• is_core
• nbhd140_id (from AREA_SHORT_CODE)
• nbhd140_name (from AREA_NAME)
• region_flag: how the label was found (exact match, nearest polygon, backup coordinates)

Validation:
• Check the counts per municipality against the proposal’s 2010–19 numbers (Toronto 12,135; Scarborough 3,807; North York 3,546; Etobicoke 1,974; York 856; East York 581). || 
---
F8 || Number of inspections (DineSafe) || Abdullah || Done || • Number of food-safety inspections recorded at this address in the 3 years before the business opened.
• Describes the history of the premises, not the quality of the new business. || • DineSafe (current) and DineSafe historical 2001–2023: Establishment ID, Inspection ID, Establishment Name, Establishment Address, Inspection Date, Latitude, Longitude
• F0 geocoded openings table || Steps:
• Stack the yearly historical files and the current file into one table.
• Keep one row per inspection: one row per Inspection ID (or per Establishment ID plus Inspection Date). The raw file has one row per infraction, so the same inspection repeats.
• Clean Establishment Address the same way as licence addresses and attach the F0 address key. If the address doesn’t match, use Latitude and Longitude within about 25 m.
• For each opening, count inspections at the same key with Inspection Date in the 3 years before the opening date.

Output columns:
• n_insp_prior3y: the count
• any_insp_prior: 1 if the count is 1 or more, otherwise 0
• dinesafe_matched: 1 if the address was found in DineSafe at all, otherwise 0

Validation:
• Add a test that every counted Inspection Date is before the opening date.
• Re-run the guide’s survivor check on our snapshot: the share of early-cancelled licences with a DineSafe match against the share of active ones. || 
---
F9 || Population density ||  || In progress || People per km² in the business's neighbourhood (140-model), from the last census before the opening.
Output column: pop_density. || Neighbourhood Profiles 2006 / 2011 / 2016 (140 model)
Neighbourhoods 140 polygons (point-in-polygon join)
Business Licences + Address Points (location of each licence) || STEP 1 - Base table. Business Licences: keep Category = EATING OR DRINKING ESTABLISHMENT or TAKE-OUT OR RETAIL FOOD ESTABLISHMENT, Issued between 2010-01-01 and 2019-12-31. Keep Licence No. (= ID), Issued (= opening_date), Licence Address Line 1, Ward.
STEP 2 - Coordinates. Clean the address (upper case, drop ', #unit', street suffix CIR->CRCL, TRAIL->TRL, ...). JOIN to Address Points on cleaned address = ADDRESS_FULL. If that address exists in 2+ wards, keep the one whose WARD = licence Ward. Fallbacks: drop the letter/range from the number (325B -> 325), then the nearest house number on the same side of the street (within 20).
STEP 3 - Neighbourhood. SPATIAL JOIN each point (EPSG:2952) into the 140 Neighbourhood polygons -> nbhd_id = AREA_SHORT_CODE.
STEP 4 - Census year = last Census Day before opening_date: 2006-05-16 / 2011-05-10 / 2016-05-10.
STEP 5 - Census table. In each Profiles CSV the neighbourhoods are COLUMNS and the variables are ROWS. Take population (2006 _id 2, 2011 _id 1, 2016 _id 3) and land area (2016 _id 9, used for every year). Turn the column names into nbhd_id with 2016 row _id 1 'Neighbourhood Number'.
STEP 6 - pop_density = population / land area -> one row per (nbhd_id, census_year).
STEP 7 - JOIN the licence table (steps 3+4) to step 6 ON (nbhd_id, census_year).

EXAMPLE - B71-3962465, SAMA FALAFEL HALAL FOODS, 2379 DUNDAS ST W, Ward 4, issued 2010-01-01:
step 2: exact match '2379 Dundas St W' (Ward 04) -> lat 43.6574, lon -79.4530
step 3: the point falls in High Park North -> nbhd_id 88
step 4: 2010-01-01 is after 2006-05-16 and before 2011-05-10 -> census 2006
step 5: 2006 file, column 'High Park North': population (_id 2) = 20,969; land area (2016 _id 9) = 1.89 km2
step 6: 20,969 / 1.89 = 11,094.7 -> pop_density = 11,095 people per km2
Code: projectImplementation/01_feature_extraction_F9_F10_F11/F9_F10_F11_features.ipynb, sections 1-5 || 
---
F10 || Socio-economic: household income rank (+ renter share) ||  || In progress || How well-off the neighbourhood is: rank 1 (poorest) to 140 (richest) by median household income, within the census year; plus the share of renter households.
Output columns: income_rank, income_pctile (= rank/140), renter_share. || Neighbourhood Profiles 2006 / 2011 / 2016 (140 model): household total income brackets, households by tenure || STEP 1-4 - Same base table, coordinates, neighbourhood and census year as F9.
STEP 5 - Household TOTAL income brackets from that census year's file (neighbourhoods are columns): 2006 _id 565-575 | 2011 _id 728-740 | 2016 _id 1039-1041, 1022, 1042-1052, 1029, 1036, 269, 1054 (2016 rows are out of order in the file; _id 1053 '$100,000 and over' is a subtotal, skip it).
STEP 6 - Median per neighbourhood: add up households bracket by bracket until you pass half of all households; inside that bracket interpolate: median = bracket lower bound + (half - households below) / households in bracket x bracket width.
STEP 7 - income_rank = rank of the 140 medians WITHIN the same census year (1 = poorest, 140 = richest); income_pctile = rank / 140.
STEP 8 - renter_share = renter households / households by tenure (2006 _id 1176 / 1174; 2011 _id 1306 / 1304; 2016 _id 1630 / 1628).
STEP 9 - JOIN to the licence table ON (nbhd_id, census_year), as in F9.

EXAMPLE - same licence B71-3962465 -> High Park North (nbhd 88), census 2006:
step 5: brackets <$10k ... $100k+ = 700 | 1,175 | 980 | 1,110 | 935 | 1,005 | 750 | 680 | 500 | 390 | 2,105 = 10,330 households
step 6: half = 5,165. Households under $50k = 4,900; the $50-60k bracket has 1,005 -> median = 50,000 + (5,165 - 4,900) / 1,005 x 10,000 = $52,637
step 7: $52,637 is 70th of the 140 neighbourhoods in 2006 -> income_rank 70, income_pctile 0.50
step 8: Rented (_id 1176) 7,020 / tenure total (_id 1174) 10,330 -> renter_share 0.68
Code: projectImplementation/01_feature_extraction_F9_F10_F11/F9_F10_F11_features.ipynb, section 6 || 
---
F11 || Distance to nearest OPEN subway/RT station ||  || In progress || Straight-line distance (m) from the business to the nearest subway/RT station carrying passengers on the opening date.
Output columns: dist_station_m, log_dist_station, station_within_500m, nearest_station. || TTC GTFS archived 2017-07-26 (Internet Archive copy of the City feed; has Line 3) -> data/raw/ttc_gtfs_2017/
TTC GTFS current (6 Spadina-extension stations)
data/reference/ttc_station_dates.csv || STEP 1-2 - Same base table and coordinates as F9; project the points to EPSG:2952 (metres).
STEP 3 - Stations for 2010 - Dec 2017 from the archived GTFS of 2017-07-26: routes.txt (route_type = 1, i.e. subway/RT) -> trips.txt (JOIN on route_id) -> stop_times.txt (JOIN on trip_id) -> stops.txt (JOIN on stop_id). Group platforms by name ('X STATION - NORTHBOUND PLATFORM' -> 'X STATION'); point = mean lat/lon. Drop 5 track stops (... POCKET, ... ARRIVE, DAVIS BUILD-UP).
STEP 4 - Add the 6 Spadina-extension stations from the current GTFS, built the same way.
STEP 5 - Dates from data/reference/ttc_station_dates.csv: extension stations open_from 2017-12-17; stations served only by Line 3 (SRT) open_until 2023-07-24; all others open for the whole 2010-19 period.
STEP 6 - For each licence keep the stations with open_from <= opening_date < open_until, compute the distance to each, take the smallest.
STEP 7 - dist_station_m = that distance; log_dist_station = ln(dist_station_m); station_within_500m = 1 if <= 500 m; nearest_station = its name.

EXAMPLE - same licence B71-3962465, 2379 DUNDAS ST W, issued 2010-01-01:
step 5: on 2010-01-01 the 6 extension stations are not open yet; SRT stations are -> 70 station points eligible
step 6: the nearest is DUNDAS WEST STATION, 48 m away
step 7: dist_station_m 48.4, log_dist_station 3.88, station_within_500m 1
(Contrast: a licence near York University issued in 2016 is ~4.1 km from an open station; one issued after 2017-12-17 is ~0.4 km.)
Code: projectImplementation/01_feature_extraction_F9_F10_F11/F9_F10_F11_features.ipynb, section 7 || 
---
DATASETS: everything we have downloaded (data/manifest.json). Download all with data_prep/download.py; raw files are git-ignored. City of Toronto data = Open Government Licence - Toronto. ||  ||  ||  ||  ||  ||  || 
---
Dataset ||  ||  ||  || Link ||  ||  || 
---
Business Licences and Permits ||  ||  ||  || https://open.toronto.ca/dataset/municipal-licensing-and-standards-business-licences-and-permits/ ||  ||  || 
---
Business Licences - readme ||  ||  ||  || https://open.toronto.ca/dataset/municipal-licensing-and-standards-business-licences-and-permits/ ||  ||  || 
---
Address Points ||  ||  ||  || https://open.toronto.ca/dataset/address-points-municipal-toronto-one-address-repository/ ||  ||  || 
---
Address Points - feature codes readme ||  ||  ||  || https://open.toronto.ca/dataset/address-points-municipal-toronto-one-address-repository/ ||  ||  || 
---
DineSafe (current) ||  ||  ||  || https://open.toronto.ca/dataset/dinesafe/ ||  ||  || 
---
DineSafe historical 2001-2023 ||  ||  ||  || https://open.toronto.ca/dataset/dinesafe/ ||  ||  || 
---
Neighbourhoods (140 model, historical) ||  ||  ||  || https://open.toronto.ca/dataset/neighbourhoods/ ||  ||  || 
---
Neighbourhood Profiles 2006 ||  ||  ||  || https://open.toronto.ca/dataset/neighbourhood-profiles/ ||  ||  || 
---
Neighbourhood Profiles 2011 ||  ||  ||  || https://open.toronto.ca/dataset/neighbourhood-profiles/ ||  ||  || 
---
Neighbourhood Profiles 2016 ||  ||  ||  || https://open.toronto.ca/dataset/neighbourhood-profiles/ ||  ||  || 
---
Traffic Volumes at Intersections (TMC) ||  ||  ||  || https://open.toronto.ca/dataset/traffic-volumes-at-intersections-for-all-modes/ ||  ||  || 
---
TTC Routes and Schedules (GTFS) ||  ||  ||  || https://open.toronto.ca/dataset/ttc-routes-and-schedules/ ||  ||  || 
---
TTC official opening dates (web page) ||  ||  ||  || https://www.ttc.ca/transparency-and-accountability/Operating-Statistics/Operating-Statistics---2024/Official-Opening-Dates ||  ||  || 
---
TTC Spadina extension page (2017) ||  ||  ||  || https://www.ttc.ca/en/transparency-and-accountability/Operating-Statistics/operating-statistics---2017/spadina-subway-extension ||  ||  || 
---
TTC station dates (built by us) ||  ||  ||  || Built by data_prep/download.py from the two TTC pages above ||  ||  || 
---
TTC GTFS archived 2017 (transit.land) ||  ||  ||  || https://www.transit.land/feeds/f-dpz8-ttc/versions/72e6819d7a6e7b5012e80ce2a834d0b02034f3a1 ||  ||  || 
---
