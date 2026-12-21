"""
Data preparation script for the ASHRAE Great Energy Predictor III dataset.

Steps:
1. Verify raw Kaggle CSV files exist, are non-empty, and have required columns.
2. Load building metadata, weather, and electricity readings (meter == 0) in chunks.
3. Engineer consistent time, cyclical, and building-age features.
4. Audit and clean duplicates, invalid targets, and documented Site 0 quirks.
5. Build building-level clustering profiles from ALL valid buildings.
6. Create a diverse, stratified laptop-friendly sample for supervised modeling.
7. Save energy_sample.csv, building_profiles.csv, and prep_audit.json.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from src.preprocessing import engineer_features
    from src.utils import AUDIT_FILE, BUILDING_FILE, DATA_FILE, PROCESSED_DIR, RANDOM_SEED, RAW_DIR
except ModuleNotFoundError:
    from preprocessing import engineer_features
    from utils import AUDIT_FILE, BUILDING_FILE, DATA_FILE, PROCESSED_DIR, RANDOM_SEED, RAW_DIR


SELECTED_SITES = [0, 1, 2, 3]        # Four diverse real-world campus/building sites
METER_TYPE = 0                       # 0 = electricity
MAX_ROWS = 120_000                   # Fast to train while well above 10,000-row minimum
MAX_BUILDINGS = 565                  # Include all valid buildings across sites 0-3 for smoother floor-area coverage
MIN_BUILDING_HOURS = 24              # Minimum valid hourly readings per building profile
SITE0_OUTAGE_CUTOFF = "2016-05-21"   # Documented ASHRAE Site 0 early-2016 zero outage
SITE0_KBTU_TO_KWH = 0.2931           # Convert Site 0 electricity from kBTU to kWh

REQUIRED_COLUMNS = {
    "train.csv": {"building_id", "meter", "timestamp", "meter_reading"},
    "building_metadata.csv": {"site_id", "building_id", "primary_use", "square_feet", "year_built"},
    "weather_train.csv": {"site_id", "timestamp", "air_temperature"},
}


def verify_raw_files(raw_dir: Path = RAW_DIR) -> dict:
    """Confirm all three raw Kaggle CSVs exist, are non-empty, and contain expected columns."""
    raw_dir = Path(raw_dir)
    info = {}

    for filename, needed_cols in REQUIRED_COLUMNS.items():
        path = raw_dir / filename
        if not path.exists():
            raise FileNotFoundError(
                f"Missing required file: {path}. Download it from the Kaggle ASHRAE "
                "Great Energy Predictor III competition and place it in data/raw/."
            )
        size_bytes = path.stat().st_size
        if size_bytes == 0:
            raise ValueError(f"Raw dataset file is empty: {path}")

        header_cols = set(pd.read_csv(path, nrows=0).columns)
        missing_cols = sorted(needed_cols - header_cols)
        if missing_cols:
            raise ValueError(f"{path} is missing required columns: {missing_cols}")

        info[filename] = {"path": str(path), "size_bytes": int(size_bytes)}

    return info


def load_and_merge(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load and merge metadata, weather, and filtered electricity meter readings."""
    raw_dir = Path(raw_dir)
    verify_raw_files(raw_dir)

    print("Loading metadata and weather...")
    buildings = pd.read_csv(raw_dir / "building_metadata.csv")
    buildings = buildings[buildings["site_id"].isin(SELECTED_SITES)].copy()
    valid_building_ids = set(buildings["building_id"].unique())

    weather = pd.read_csv(raw_dir / "weather_train.csv", parse_dates=["timestamp"])
    weather = weather[weather["site_id"].isin(SELECTED_SITES)].copy()

    print("Reading train.csv in chunks to keep memory usage low...")
    chunks = []
    for chunk in pd.read_csv(
        raw_dir / "train.csv",
        parse_dates=["timestamp"],
        chunksize=500_000,
    ):
        filtered = chunk[
            (chunk["meter"] == METER_TYPE)
            & (chunk["building_id"].isin(valid_building_ids))
        ]
        if not filtered.empty:
            chunks.append(filtered)

    if not chunks:
        raise ValueError(
            f"No electricity rows (meter == {METER_TYPE}) found for sites {SELECTED_SITES}."
        )

    train_df = pd.concat(chunks, ignore_index=True)
    print(f"Filtered electricity rows across sites {SELECTED_SITES}: {len(train_df):,}")

    df = train_df.merge(buildings, on="building_id", how="left")
    df = df.merge(weather, on=["site_id", "timestamp"], how="left")
    df = df.sort_values("timestamp").reset_index(drop=True)
    df = engineer_features(df)
    return df


def _top_missing_pct(df: pd.DataFrame, top_n: int = 10) -> dict:
    pct = (df.isna().mean() * 100).sort_values(ascending=False).head(top_n).round(2)
    return {col: float(val) for col, val in pct.items() if val > 0}


def audit_and_clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Remove duplicates, invalid targets, and documented ASHRAE Site 0 quirks.
    Returns the cleaned DataFrame and a structured before/after audit dictionary.
    """
    cleaned = df.copy()
    rows_before = int(len(cleaned))
    cols_before = int(cleaned.shape[1])
    buildings_before = int(cleaned["building_id"].nunique())
    missing_before = _top_missing_pct(cleaned)

    print("\n--- Audit Before Cleaning ---")
    print(f"Shape: {cleaned.shape} | Buildings: {buildings_before}")
    print(f"Top missing (%): {missing_before}")

    # 1. Remove exact duplicate rows and duplicate (building_id, meter, timestamp) keys
    cleaned = cleaned.drop_duplicates()
    cleaned = cleaned.drop_duplicates(subset=["building_id", "meter", "timestamp"])
    duplicates_removed = rows_before - int(len(cleaned))

    # 2. Drop missing or negative electricity readings (physically invalid)
    before_target_check = int(len(cleaned))
    cleaned["meter_reading"] = pd.to_numeric(cleaned["meter_reading"], errors="coerce")
    cleaned = cleaned[cleaned["meter_reading"].notna() & (cleaned["meter_reading"] >= 0)].copy()
    invalid_target_removed = before_target_check - int(len(cleaned))

    # 3. Handle documented ASHRAE Site 0 early-2016 zero-reading meter outage
    site0_outage_mask = (
        (cleaned["site_id"] == "0")
        & (cleaned["timestamp"] < pd.Timestamp(SITE0_OUTAGE_CUTOFF))
        & (cleaned["meter_reading"] == 0)
    )
    site0_outage_zeros_removed = int(site0_outage_mask.sum())
    cleaned = cleaned[~site0_outage_mask].copy()

    # 4. Convert remaining Site 0 electricity readings from kBTU to kWh for unit consistency
    site0_mask = cleaned["site_id"] == "0"
    site0_unit_converted = bool(site0_mask.any())
    if site0_unit_converted:
        cleaned.loc[site0_mask, "meter_reading"] = (
            cleaned.loc[site0_mask, "meter_reading"] * SITE0_KBTU_TO_KWH
        )

    cleaned = cleaned.sort_values("timestamp").reset_index(drop=True)
    remaining_zero_readings = int((cleaned["meter_reading"] == 0).sum())
    missing_after = _top_missing_pct(cleaned)

    audit = {
        "selected_sites": SELECTED_SITES,
        "meter_type": METER_TYPE,
        "rows_before": rows_before,
        "cols_before": cols_before,
        "buildings_before": buildings_before,
        "missing_pct_before_top10": missing_before,
        "duplicates_removed": duplicates_removed,
        "invalid_target_removed": invalid_target_removed,
        "site0_outage_cutoff": SITE0_OUTAGE_CUTOFF,
        "site0_outage_zeros_removed": site0_outage_zeros_removed,
        "site0_unit_converted": site0_unit_converted,
        "site0_kbtu_to_kwh_factor": SITE0_KBTU_TO_KWH,
        "remaining_zero_readings": remaining_zero_readings,
        "rows_after": int(len(cleaned)),
        "cols_after": int(cleaned.shape[1]),
        "buildings_after": int(cleaned["building_id"].nunique()),
        "missing_pct_after_top10": missing_after,
    }

    print("--- Audit After Cleaning ---")
    print(f"Duplicates removed: {duplicates_removed:,}")
    print(f"Invalid/negative target rows removed: {invalid_target_removed:,}")
    print(f"Site 0 outage zero rows removed (< {SITE0_OUTAGE_CUTOFF}): {site0_outage_zeros_removed:,}")
    print(f"Site 0 kBTU->kWh converted: {site0_unit_converted} (x{SITE0_KBTU_TO_KWH})")
    print(f"Remaining zero readings kept: {remaining_zero_readings:,}")
    print(f"Shape after cleaning: {cleaned.shape} | Buildings: {audit['buildings_after']}")
    return cleaned, audit


def build_building_profiles(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate per-building features for unsupervised clustering (no target label).
    Runs on ALL cleaned buildings before row subsampling to preserve cluster diversity.
    """
    profiles = df.groupby("building_id", as_index=False).agg(
        n_hours=("meter_reading", "count"),
        site_id=("site_id", "first"),
        primary_use=("primary_use", "first"),
        square_feet=("square_feet", "first"),
        building_age=("building_age", "median"),
        mean_consumption=("meter_reading", "mean"),
        std_consumption=("meter_reading", "std"),
        max_consumption=("meter_reading", "max"),
        avg_air_temp=("air_temperature", "mean"),
    )

    # Vectorized weekend-to-weekday ratio (avoids slow per-group outer lookups)
    weekday_mean = df.loc[df["is_weekend"] == 0].groupby("building_id")["meter_reading"].mean()
    weekend_mean = df.loc[df["is_weekend"] == 1].groupby("building_id")["meter_reading"].mean()
    weekend_ratio = weekend_mean / (weekday_mean + 1e-6)
    profiles["weekend_ratio"] = profiles["building_id"].map(weekend_ratio)

    profiles["energy_intensity"] = profiles["mean_consumption"] / (profiles["square_feet"] + 1e-6)

    # Exclude buildings with too few readings or zero peak consumption
    profiles = profiles[
        (profiles["n_hours"] >= MIN_BUILDING_HOURS) & (profiles["max_consumption"] > 0)
    ].copy()
    profiles = profiles.drop(columns=["n_hours"]).reset_index(drop=True)
    return profiles


def sample_for_modeling(
    df: pd.DataFrame,
    max_rows: int = MAX_ROWS,
    max_buildings: int = MAX_BUILDINGS,
    random_state: int = RANDOM_SEED,
) -> pd.DataFrame:
    """
    Select a diverse, stratified set of buildings across (site_id, primary_use),
    then cap rows evenly per building so supervised models see broad variety
    across all 12 months, days of week, and hours.
    """
    rng = np.random.default_rng(random_state)
    b_meta = (
        df.groupby("building_id", as_index=False)
        .agg(site_id=("site_id", "first"), primary_use=("primary_use", "first"))
        .sort_values("building_id")
    )
    b_meta["strata"] = b_meta["site_id"].fillna("missing") + "|" + b_meta["primary_use"].fillna("missing")

    total_buildings = len(b_meta)
    if total_buildings <= max_buildings:
        selected_ids = b_meta["building_id"].tolist()
    else:
        # Allocate building quota proportionally across strata (min 1 when possible)
        strata_groups = {
            name: sorted(grp["building_id"].tolist())
            for name, grp in b_meta.groupby("strata")
        }
        selected_ids = []
        leftovers = []
        for name in sorted(strata_groups.keys()):
            ids = strata_groups[name].copy()
            rng.shuffle(ids)
            share = max(1, int(round(max_buildings * (len(ids) / total_buildings))))
            take = min(share, len(ids))
            selected_ids.extend(ids[:take])
            leftovers.extend(ids[take:])

        # Adjust exact count to max_buildings deterministically
        if len(selected_ids) > max_buildings:
            rng.shuffle(selected_ids)
            selected_ids = selected_ids[:max_buildings]
        elif len(selected_ids) < max_buildings and leftovers:
            rng.shuffle(leftovers)
            selected_ids.extend(leftovers[: max_buildings - len(selected_ids)])

    sampled = df[df["building_id"].isin(selected_ids)].copy()

    # Cap rows evenly per building without losing seasonal or hourly diversity
    if len(sampled) > max_rows:
        n_selected = sampled["building_id"].nunique()
        rows_per_building = max(1, max_rows // n_selected)
        parts = []
        for _, grp in sampled.groupby("building_id"):
            if len(grp) > rows_per_building:
                parts.append(grp.sample(n=rows_per_building, random_state=random_state))
            else:
                parts.append(grp)
        sampled = pd.concat(parts, ignore_index=True)

    return sampled.sort_values("timestamp").reset_index(drop=True)


def run_data_prep(
    raw_dir: Path = RAW_DIR,
    out_dir: Path = PROCESSED_DIR,
    max_rows: int = MAX_ROWS,
    max_buildings: int = MAX_BUILDINGS,
) -> dict:
    """Execute the full data preparation pipeline and write processed artifacts."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_merged = load_and_merge(raw_dir=raw_dir)
    cleaned, audit = audit_and_clean(raw_merged)

    # Build clustering profiles from ALL cleaned buildings before sampling rows
    profiles = build_building_profiles(cleaned)
    profiles_path = out_dir / BUILDING_FILE.name
    profiles.to_csv(profiles_path, index=False)

    # Create stratified, diverse subset for supervised modeling
    sampled = sample_for_modeling(cleaned, max_rows=max_rows, max_buildings=max_buildings)
    sample_path = out_dir / DATA_FILE.name
    sampled.to_csv(sample_path, index=False)

    audit["sampled_rows"] = int(len(sampled))
    audit["sampled_buildings"] = int(sampled["building_id"].nunique())
    audit["building_profiles_count"] = int(len(profiles))

    audit_path = out_dir / AUDIT_FILE.name
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print(f"\nSaved processed hourly sample to {sample_path} ({sampled.shape[0]:,} rows x {sampled.shape[1]} cols, {audit['sampled_buildings']} buildings)")
    print(f"Saved building clustering profiles to {profiles_path} ({profiles.shape[0]:,} buildings x {profiles.shape[1]} cols)")
    print(f"Saved preprocessing audit to {audit_path}")
    return audit


def main():
    run_data_prep()


if __name__ == "__main__":
    main()
