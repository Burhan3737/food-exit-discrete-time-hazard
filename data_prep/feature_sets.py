"""Modelling metadata: the single source of truth for feature files, feature groups, model
feature sets, per-column transforms and column documentation.

Used by build_dataset.py (which columns to join and keep, the data dictionary) and by
model_data.py (which columns go into a design matrix and how they are transformed).

Feature sets
  baseline        business attributes only (Model A)
  full            baseline + every LOCATION group except `other_food_context` (Model B)
  Names can be combined: "baseline+competition", "full-census", "full+other_food_context",
  "full+dinesafe_history" (sensitivity only). See resolve_feature_set().
"""
from __future__ import annotations

KEY = ["licence_no", "opening_date"]

# ---- Feature files (column contract) --------------------------------------------------
F0_FILE = "f0_openings.csv"
F0_COLUMNS = ["licence_no", "opening_date", "business_id", "split", "category", "address_clean",
              "address_point_id", "building_key", "x_2952", "y_2952", "lat", "lon", "ward",
              "geocode_method", "matched_exact", "n_licences", "last_cancel_date", "e2_exit",
              "exit_date", "exit_year", "e1_exit_last", "e3_exit_last"]
LICENCES_FILE = "f0_licences.csv"

# file -> (feature id, contract columns without the key)
FEATURE_FILES: dict[str, tuple[str, list[str]]] = {
    "f1_category.csv": ("F1", ["food_type", "is_eating"]),
    "f2_operator_history.csv": ("F2", ["n_chain_other_addr", "is_chain", "n_operator_prior_licences",
                                       "n_operator_prior_cancels", "operator_has_prior_licence",
                                       "operator_has_prior_cancel", "operator_name_missing"]),
    "f3_opening_time.csv": ("F3", ["opening_month", "opening_season", "opening_year", "opening_year_c"]),
    "f4_same_category.csv": ("F4", ["n_same_cat_0_100m", "n_same_cat_100_250m", "n_same_cat_250_500m",
                                    "dens_same_cat_0_100m", "dens_same_cat_100_250m",
                                    "dens_same_cat_250_500m"]),
    "f5_other_category.csv": ("F5", ["n_other_cat_0_250m", "n_retail_food_0_250m"]),
    "f6_same_address.csv": ("F6", ["n_food_same_addr", "n_same_type_same_addr", "shared_addr"]),
    "f7_region.csv": ("F7", ["former_municipality", "is_core", "nbhd140_id", "nbhd140_name", "region_flag"]),
    "f8_dinesafe.csv": ("F8", ["n_insp_prior3y", "n_insp_prior5y", "any_insp_prior", "dinesafe_matched"]),
    "f9_f10_census.csv": ("F9/F10", ["census_year", "pop_density", "income_rank", "income_pctile",
                                     "renter_share"]),
    "f11_station.csv": ("F11", ["dist_station_m", "log_dist_station", "station_within_500m",
                                "nearest_station"]),
}
# Files the builder cannot run without, even with --allow-missing (F7 gives the cluster id
# and the eligibility rule).
REQUIRED_FILES = ("f7_region.csv",)

# ---- Feature groups -------------------------------------------------------------------
BASELINE = ["is_eating", "is_chain", "n_operator_prior_licences", "operator_has_prior_cancel",
            "opening_season", "opening_year_c"]

# Location groups, in the order used for add-one-group ablations.
LOCATION_GROUPS: dict[str, list[str]] = {
    # F4: densities (count / ring area), as in the project guide; counts are kept in
    # openings.csv for description. Three rings so the 0-100 vs 100-250 m contrast is testable.
    "competition": ["dens_same_cat_0_100m", "dens_same_cat_100_250m", "dens_same_cat_250_500m"],
    # F5: "needs decision" in the tracker, so it is a separate toggle and NOT in FULL.
    "other_food_context": ["n_other_cat_0_250m"],
    # F6: count of other food businesses in the building + the shared-building flag
    # (the flag carries the 0 -> 1 jump, the log count the dose).
    "same_building": ["n_food_same_addr", "shared_addr"],
    "region": ["is_core"],
    # F9/F10: Spearman density~renter 0.69 and income~renter -0.62 on the openings; check
    # VIFs before reading single coefficients, the group test is the reliable one.
    "census": ["pop_density", "income_pctile", "renter_share"],
    "transit": ["log_dist_station"],
}
# Never in the main model: DineSafe history exists only for survivors (survivor-biased).
SENSITIVITY_GROUPS: dict[str, list[str]] = {"dinesafe_history": ["any_insp_prior"]}

FULL_EXCLUDED_GROUPS = ("other_food_context",)
FULL_GROUPS = [g for g in LOCATION_GROUPS if g not in FULL_EXCLUDED_GROUPS]
FULL = BASELINE + [c for g in FULL_GROUPS for c in LOCATION_GROUPS[g]]

CLUSTER = "nbhd140_id"     # clustered standard errors by 140-model neighbourhood

# Every column a model may use; the person-period tables carry all of them (raw).
ALL_MODEL_COLUMNS = list(dict.fromkeys(
    BASELINE + [c for cols in LOCATION_GROUPS.values() for c in cols]
    + [c for cols in SENSITIVITY_GROUPS.values() for c in cols]))

ALL_GROUPS: dict[str, list[str]] = {"baseline": BASELINE, **LOCATION_GROUPS, **SENSITIVITY_GROUPS}


def resolve_feature_set(spec: str | list[str]) -> list[str]:
    """'baseline' | 'full' | 'full-census' | 'baseline+competition+transit' |
    'full+other_food_context' | 'full+dinesafe_history', or an explicit list of columns."""
    if isinstance(spec, (list, tuple)):
        unknown = [c for c in spec if c not in ALL_MODEL_COLUMNS]
        if unknown:
            raise ValueError(f"not model columns: {unknown}")
        return list(dict.fromkeys(spec))
    import re
    parts = re.split(r"([+-])", spec.replace(" ", ""))
    head, rest = parts[0], parts[1:]
    if head == "baseline":
        cols = list(BASELINE)
    elif head == "full":
        cols = list(FULL)
    else:
        raise ValueError(f"feature set must start with 'baseline' or 'full', got {spec!r}")
    for op, name in zip(rest[::2], rest[1::2]):
        if name not in ALL_GROUPS:
            raise ValueError(f"unknown group {name!r}; groups: {sorted(ALL_GROUPS)}")
        g = ALL_GROUPS[name]
        cols = cols + [c for c in g if c not in cols] if op == "+" else [c for c in cols if c not in g]
    return cols


def ablation_sets(kind: str = "add_one") -> dict[str, list[str]]:
    """add_one: baseline + each location group alone (incl. other_food_context).
    leave_one_out: full minus each FULL group. Both include the two reference fits."""
    out = {"baseline": list(BASELINE), "full": list(FULL)}
    if kind == "add_one":
        for g in LOCATION_GROUPS:
            out[f"baseline+{g}"] = resolve_feature_set(f"baseline+{g}")
    elif kind == "leave_one_out":
        for g in FULL_GROUPS:
            out[f"full-{g}"] = resolve_feature_set(f"full-{g}")
    else:
        raise ValueError("kind must be 'add_one' or 'leave_one_out'")
    return out


# ---- Transforms (applied in model_data.py; z-score fitted on train only) ---------------
# kind: flag (0/1, untouched) | log1p | log | none | categorical
# scale: z-score after the transform, mean/sd from the training rows.
TRANSFORMS: dict[str, dict] = {
    "is_eating": {"kind": "flag", "scale": False},
    "is_chain": {"kind": "flag", "scale": False},
    "n_operator_prior_licences": {"kind": "log1p", "scale": True},
    "operator_has_prior_cancel": {"kind": "flag", "scale": False},
    "opening_season": {"kind": "categorical", "scale": False},
    # kept in years (coefficient = change per opening year), centred at 2010 by F3
    "opening_year_c": {"kind": "none", "scale": False},
    "dens_same_cat_0_100m": {"kind": "log1p", "scale": True},
    "dens_same_cat_100_250m": {"kind": "log1p", "scale": True},
    "dens_same_cat_250_500m": {"kind": "log1p", "scale": True},
    "n_other_cat_0_250m": {"kind": "log1p", "scale": True},
    "n_food_same_addr": {"kind": "log1p", "scale": True},
    "shared_addr": {"kind": "flag", "scale": False},
    "is_core": {"kind": "flag", "scale": False},
    # log1p, not log: a few census tracts / DAs can have density 0
    "pop_density": {"kind": "log1p", "scale": True},
    "income_pctile": {"kind": "none", "scale": True},
    "renter_share": {"kind": "none", "scale": True},
    "log_dist_station": {"kind": "none", "scale": True},   # already log-transformed by F11
    "any_insp_prior": {"kind": "flag", "scale": False},
}
# Fixed levels; the first is the reference (dropped). Winter is a fixed, data-independent
# reference so coefficients mean the same thing in every split, definition and ablation.
CATEGORICAL_LEVELS: dict[str, list[str]] = {"opening_season": ["Winter", "Spring", "Summer", "Fall"]}

# The licence-year index k enters as one dummy per year (k_1, k_2, ...) with no intercept:
# the discrete-time baseline hazard. Levels are taken from the training rows.
K_PREFIX = "k_"

# ---- Column documentation ---------------------------------------------------------------
# column -> (feature id, group, type, description, unit / values)
COLUMN_DOCS: dict[str, tuple[str, str, str, str, str]] = {
    # F0 base
    "licence_no": ("F0", "id", "str", "Licence number of the business's first licence (opening licence); key part 1", "e.g. B71-3962465"),
    "opening_date": ("F0", "id", "date", "Issued date of the first licence = opening date; key part 2", "YYYY-MM-DD"),
    "business_id": ("F0", "id", "str", "Business (licence chain linked by E2) id = licence number of its first licence", "same as licence_no for openings"),
    "split": ("F0", "id", "category", "Chronological split by opening year", "train 2010-14 / validate 2015 / test 2016-17 / unused 2018-19 / production 2022-23 (evaluation only)"),
    "category": ("F0", "descriptive", "category", "Licence category of the first licence", "EATING OR DRINKING ESTABLISHMENT, EXPANDED ..., TAKE-OUT OR RETAIL FOOD ESTABLISHMENT"),
    "address_clean": ("F0", "descriptive", "str", "Cleaned licence address (no unit)", "e.g. 123 QUEEN ST W"),
    "address_point_id": ("F0", "descriptive", "str", "Matched Toronto Address Point id", "blank if unmatched"),
    "building_key": ("F0", "descriptive", "str", "Building key: 'AP' + root Address Point id (mall = one building), else 'TXT:' + address", "AP<id> / TXT:<address>"),
    "x_2952": ("F0", "descriptive", "float", "Easting, NAD83(CSRS) / MTM zone 10", "metres, EPSG:2952; NaN if no coordinates"),
    "y_2952": ("F0", "descriptive", "float", "Northing, NAD83(CSRS) / MTM zone 10", "metres, EPSG:2952; NaN if no coordinates"),
    "lat": ("F0", "descriptive", "float", "Latitude", "degrees, EPSG:4326"),
    "lon": ("F0", "descriptive", "float", "Longitude", "degrees, EPSG:4326"),
    "ward": ("F0", "descriptive", "int", "Ward on the licence record", "1-25"),
    "geocode_method": ("F0", "descriptive", "category", "How the address was geocoded", "exact, ward_tiebreak, number_fix, nearest_number, dinesafe, unmatched"),
    "matched_exact": ("F0", "descriptive", "flag", "Geocoded by exact address (incl. ward tie-break)", "0/1"),
    "n_licences": ("F0", "descriptive", "int", "Licences in the business's E2 chain (all years)", "count"),
    "last_cancel_date": ("F0", "descriptive", "date", "Cancel date of the chain's last licence if every licence is cancelled", "YYYY-MM-DD or blank"),
    "e2_exit": ("F0", "label", "flag", "E2 (main): business exited = every licence cancelled, no same-name successor in the building within the window, last cancel <= snapshot - 180 d", "0/1"),
    "exit_date": ("F0", "label", "date", "E2 exit date (= last_cancel_date when e2_exit = 1)", "YYYY-MM-DD or blank"),
    "exit_year": ("F0", "label", "int", "E2 licence-year of exit: ceil(((exit - opening).days - 365.25/2) / 365.25), min 1", "1, 2, ... or blank"),
    "e1_exit_last": ("F0", "descriptive", "flag", "F0 helper: every licence in the chain is cancelled (no still-open rule). Not the E1 label; see e1_exit", "0/1"),
    "e3_exit_last": ("F0", "descriptive", "flag", "F0 helper: E2 exit and no food licence at all issued in the building in the window around the last cancel", "0/1"),
    # Labels and flags added by build_dataset.py
    "e1_exit": ("labels", "label", "flag", "E1 (sensitivity): the FIRST licence was cancelled, cancel <= snapshot - 180 d", "0/1"),
    "e1_exit_date": ("labels", "label", "date", "E1 exit date = cancel date of the first licence (f0_licences.csv)", "YYYY-MM-DD or blank"),
    "e1_exit_year": ("labels", "label", "int", "E1 licence-year of exit, same formula as exit_year", "1, 2, ... or blank"),
    "e3_exit": ("labels", "label", "flag", "E3 (sensitivity): address goes dark = e2_exit = 1 and e3_exit_last = 1", "0/1"),
    "e3_exit_date": ("labels", "label", "date", "E3 exit date (= E2 exit date when e3_exit = 1)", "YYYY-MM-DD or blank"),
    "e3_exit_year": ("labels", "label", "int", "E3 licence-year of exit (= E2 exit_year when e3_exit = 1)", "1, 2, ... or blank"),
    "e3_censor_year": ("labels", "label", "int", "E3 only: E2 exit without the address going dark; censored at this licence-year (observed through it, no event)", "1, 2, ... or blank"),
    "label_censor_date": ("labels", "label", "date", "Split censor date C (train 2016-01-01, validate 2017-12-31, test 2019-12-31, production = data snapshot)", "YYYY-MM-DD; blank for unused"),
    "k_observed": ("labels", "label", "int", "Fully resolved licence-years under C: floor((C - 180 d - opening).days / 365.25 - 0.5), min 0", "0, 1, 2, ...; blank for unused"),
    "has_coords": ("flags", "eligibility", "flag", "Opening has x/y coordinates", "0/1"),
    "model_eligible": ("flags", "eligibility", "flag", "split in train/validate/test/production AND has_coords AND nbhd140_id present (gets person-period rows)", "0/1"),
    # Person-period columns
    "k": ("person-period", "time", "int", "Licence-year index: exits up to opening + 1.5 y are year 1; year k > 1 runs from opening + (k - 0.5) y to opening + (k + 0.5) y (the k-th renewal deadline)", "1, 2, ..."),
    "event": ("person-period", "label", "flag", "Exit in this licence-year under the table's definition (only on the business's last row)", "0/1"),
    # F1
    "food_type": ("F1", "descriptive", "category", "Food type from the licence category", "EATING_DRINKING / TAKEOUT_RETAIL"),
    "is_eating": ("F1", "baseline", "flag", "Eating/drinking establishment (vs take-out/retail)", "0/1"),
    # F2
    "n_chain_other_addr": ("F2", "descriptive", "int", "Distinct other buildings where the same cleaned operating name held a food licence issued before opening", "count"),
    "is_chain": ("F2", "baseline", "flag", "Chain: n_chain_other_addr >= 5", "0/1"),
    "n_operator_prior_licences": ("F2", "baseline", "int", "Food licences of OTHER businesses held by the same cleaned client (owner) name, issued before opening", "count"),
    "n_operator_prior_cancels": ("F2", "descriptive", "int", "Of those, licences cancelled before opening", "count"),
    "operator_has_prior_licence": ("F2", "descriptive", "flag", "n_operator_prior_licences > 0", "0/1"),
    "operator_has_prior_cancel": ("F2", "baseline", "flag", "n_operator_prior_cancels > 0", "0/1"),
    "operator_name_missing": ("F2", "descriptive", "flag", "Cleaned client name empty, so operator history could not be matched", "0/1"),
    # F3
    "opening_month": ("F3", "descriptive", "int", "Month of opening", "1-12"),
    "opening_season": ("F3", "baseline", "category", "Season of opening: Dec-Feb Winter, Mar-May Spring, Jun-Aug Summer, Sep-Nov Fall (model reference: Winter)", "Winter / Spring / Summer / Fall"),
    "opening_year": ("F3", "descriptive", "int", "Year of opening", "2010-2019"),
    "opening_year_c": ("F3", "baseline", "int", "Opening year centred: year - 2010 (linear trend)", "years"),
    # F4
    "n_same_cat_0_100m": ("F4", "descriptive", "int", "Distinct same-type food businesses open on the opening day within 0-100 m (own building and F6 businesses excluded)", "count"),
    "n_same_cat_100_250m": ("F4", "descriptive", "int", "Same-type food businesses open on the opening day in the 100-250 m ring", "count"),
    "n_same_cat_250_500m": ("F4", "descriptive", "int", "Same-type food businesses open on the opening day in the 250-500 m ring", "count"),
    "dens_same_cat_0_100m": ("F4", "competition", "float", "n_same_cat_0_100m / ring area", "per km2"),
    "dens_same_cat_100_250m": ("F4", "competition", "float", "n_same_cat_100_250m / ring area", "per km2"),
    "dens_same_cat_250_500m": ("F4", "competition", "float", "n_same_cat_250_500m / ring area", "per km2"),
    # F5
    "n_other_cat_0_250m": ("F5", "other_food_context", "int", "Other-type food businesses open on the opening day within 250 m (needs decision; not in FULL)", "count"),
    "n_retail_food_0_250m": ("F5", "descriptive", "int", "TAKEOUT_RETAIL food businesses open on the opening day within 250 m, whatever the opening's type", "count"),
    # F6
    "n_food_same_addr": ("F6", "same_building", "int", "Other food businesses open in the same building on the opening day", "count"),
    "n_same_type_same_addr": ("F6", "descriptive", "int", "Same-type food businesses open in the same building on the opening day", "count"),
    "shared_addr": ("F6", "same_building", "flag", "n_food_same_addr > 0", "0/1"),
    # F7
    "former_municipality": ("F7", "descriptive", "category", "Former municipality (pre-1998)", "Toronto, East York, Etobicoke, North York, Scarborough, York"),
    "is_core": ("F7", "region", "flag", "In the former City of Toronto", "0/1"),
    "nbhd140_id": ("F7", "cluster", "int", "140-model neighbourhood id (cluster for standard errors)", "1-140"),
    "nbhd140_name": ("F7", "descriptive", "str", "140-model neighbourhood name", "text"),
    "region_flag": ("F7", "descriptive", "category", "How the neighbourhood was assigned", "exact, nearest_point, no_coords"),
    # F8
    "n_insp_prior3y": ("F8", "descriptive", "int", "DineSafe inspections at the building in the 3 years before opening", "count"),
    "n_insp_prior5y": ("F8", "descriptive", "int", "DineSafe inspections at the building in the 5 years before opening", "count"),
    "any_insp_prior": ("F8", "dinesafe_history", "flag", "Any DineSafe inspection at the building before opening (sensitivity only; survivor-biased)", "0/1"),
    "dinesafe_matched": ("F8", "descriptive", "flag", "Building appears in DineSafe at any date (coverage flag; uses post-opening data, never a model input)", "0/1"),
    # F9/F10
    "census_year": ("F9/F10", "descriptive", "int", "Census used: last census whose Census Day is before the opening", "2006 / 2011 / 2016"),
    "pop_density": ("F9/F10", "census", "float", "Population density of the opening's 140-model neighbourhood (2016 land area)", "persons per km2"),
    "income_rank": ("F9/F10", "descriptive", "float", "Rank of interpolated median household income among the 140 neighbourhoods in that census year", "1 (poorest) - 140 (richest)"),
    "income_pctile": ("F9/F10", "census", "float", "income_rank / 140", "0-1"),
    "renter_share": ("F9/F10", "census", "float", "Share of households renting in the neighbourhood", "0-1"),
    # F11
    "dist_station_m": ("F11", "descriptive", "float", "Distance to the nearest rapid-transit station open on the opening day", "metres"),
    "log_dist_station": ("F11", "transit", "float", "Natural log of dist_station_m", "ln(metres)"),
    "station_within_500m": ("F11", "descriptive", "flag", "A station open on the opening day within 500 m", "0/1"),
    "nearest_station": ("F11", "descriptive", "str", "Name of the nearest open station", "text"),
}

# Documentation order for the data dictionary
DOC_SECTIONS = ["F0", "labels", "flags", "person-period", "F1", "F2", "F3", "F4", "F5", "F6", "F7",
                "F8", "F9/F10", "F11"]


def _check() -> None:
    contract = F0_COLUMNS + [c for _, cols in FEATURE_FILES.values() for c in cols]
    missing = [c for c in contract + ALL_MODEL_COLUMNS if c not in COLUMN_DOCS]
    assert not missing, f"undocumented columns: {missing}"
    no_tf = [c for c in ALL_MODEL_COLUMNS if c not in TRANSFORMS]
    assert not no_tf, f"model columns without a transform: {no_tf}"
    bad = [c for c, t in TRANSFORMS.items() if t["kind"] == "categorical" and c not in CATEGORICAL_LEVELS]
    assert not bad, f"categorical without levels: {bad}"


_check()
