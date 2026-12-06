"""
Author: Olivia BenAoumeur
CINF 625 Final Project

Pooled version of clean_telemetry.py (from my previous research) for Movebank white-stork studies.

Differences from the single-study script (cleaning rules are the same):
  - bird IDs are prefixed with the study: "<study>__<raw id>"  (study taken from the
    file name, so the flat data folder works as is; see STUDY_KEYWORDS)
  - reads only the 4 needed columns, stores IDs as categories (much less memory)
  - speed / season / cycle_year are vectorized (no row-by-row apply)
  - optional thinning to 1 fix per hour AFTER the speed filter (THIN_TO_HOURLY).
    Later steps use one median position per day, so this barely changes results
    but cuts the file size and run time a lot, so I use this in the final project.
  - writes to a separate OUTPUT_DIR so single-study outputs stay untouched.

imports controlled by uv virtual environment. 
To run in terminal: 
uv sync
uv run python clean_telemetry.py
"""

import os
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


DATA_DIR = "/Users/bluet/white-storks/data"
OUTPUT_DIR = "/Users/bluet/white-storks/fall2026/outputs_pooled"

#filename keyword (lowercase) study id used as the prefix
STUDY_KEYWORDS = {
    "bavaria": "bavaria",
    "sw germany": "sw_germany",
    "vorarlberg": "vorarlberg",
    "kosova": "kosova",
    "sicily": "sicily",
    "oberschwaben": "oberschwaben",
    "rheinland-pfalz": "rheinland-pfalz"
}

THIN_TO_HOURLY = True      #keep the first fix in each hour
MAKE_PLOTS = True          #one trajectory plot per bird

#Based on bird behavior rather than our calendar-year
SEASON_MONTHS = {
    "breeding": [4, 5, 6, 7, 8],
    "migration_south": [9, 10],
    "winter": [11, 12, 1, 2],
    "migration_north": [3],
}
WINTER_CYCLE_SPLIT_MONTH = 7
MAX_PLAUSIBLE_SPEED_KMH = 150

#this covers for variation in CSV column titles
COLUMN_ALIASES = {
    "individual_id": ["individual-local-identifier", "individual_local_identifier",
                      "tag-local-identifier", "individual-id", "individual_id"],
    "lat": ["location-lat", "location_lat", "lat", "latitude"],
    "lon": ["location-long", "location_long", "long", "lon", "longitude"],
    "timestamp": ["timestamp", "study-local-timestamp", "date_time", "datetime"],
}


#helper functions -----
def find_column(df_columns, aliases):
    lower_cols = {c.lower(): c for c in df_columns}
    for alias in aliases:
        if alias.lower() in lower_cols:
            return lower_cols[alias.lower()]
    return None


def haversine_km(lat1, lon1, lat2, lon2):
    """
        calculating distance on earth using a formula that accounts for the Earth's radius being spherical; helpful for birds
        migrating large distances
    
        Resource: https://en.wikipedia.org/wiki/Haversine_formula
        """
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def study_id_for(path):
    name = os.path.basename(path).lower()
    for key, sid in STUDY_KEYWORDS.items():
        if key in name:
            return sid
    return Path(path).parent.name or "unknown"


def parse_timestamps(col):
    ts = pd.to_datetime(col, errors="coerce", utc=True)
    bad = ts.isna() & col.notna()
    if bad.any():                      # retry the stragglers with per-value parsing
        ts[bad] = pd.to_datetime(col[bad], format="mixed", errors="coerce", utc=True)
    return ts


def load_one_csv(path):
    cols = pd.read_csv(path, nrows=0).columns
    col_map = {}
    for std_name, aliases in COLUMN_ALIASES.items():
        found = find_column(cols, aliases)
        if found is None:
            print(f"  [SKIP] {os.path.basename(path)}: no column for '{std_name}' "
                  f"(probably a reference/metadata file). Columns: {list(cols)[:6]}...")
            return None
        col_map[found] = std_name

    id_col = next(k for k, v in col_map.items() if v == "individual_id")
    df = pd.read_csv(path, usecols=list(col_map), dtype={id_col: str}, low_memory=False)
    df = df.rename(columns=col_map)

    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df["timestamp"] = parse_timestamps(df["timestamp"])

    if df["individual_id"].isna().all():
        df["individual_id"] = Path(path).stem
    study = study_id_for(path)
    df["individual_id"] = (df["individual_id"].astype("category")
                           .cat.rename_categories(lambda c: f"{study}__{c}"))
    df["source_file"] = pd.Categorical.from_codes(
        np.zeros(len(df), dtype=np.int8), categories=[os.path.basename(path)])
    print(f"  {os.path.basename(path)} -> study '{study}': {len(df):,} rows, "
          f"{df['individual_id'].nunique()} birds")
    return df

#end of helpers----

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    plot_dir = os.path.join(OUTPUT_DIR, "trajectory_plots")
    os.makedirs(plot_dir, exist_ok=True)

    csv_paths = sorted(glob.glob(os.path.join(DATA_DIR, "**", "*.csv"), recursive=True))
    if not csv_paths:
        raise FileNotFoundError(f"No CSVs found under {DATA_DIR}.")
    print(f"Found {len(csv_paths)} CSV files\n")

    #this combines all of my CSVs and concatenates them to create the raw combined total
    all_dfs = [d for d in (load_one_csv(p) for p in csv_paths) if d is not None]
    if not all_dfs:
        raise RuntimeError("No files loaded -- check COLUMN_ALIASES.")
    combined = pd.concat(all_dfs, ignore_index=True)
    del all_dfs
    combined["individual_id"] = combined["individual_id"].astype("category")
    combined["source_file"] = combined["source_file"].astype("category")
    print(f"\nCombined raw rows: {len(combined):,}")

    # --- basic cleaning of raw combined ---

    #handling missing vals
    before = len(combined)
    combined = combined.dropna(subset=["timestamp", "lat", "lon"])
    print(f"Dropped {before - len(combined):,} rows with missing timestamp/lat/lon")

    #handling invalid coordinates
    before = len(combined)
    combined = combined[combined["lat"].between(-90, 90) & combined["lon"].between(-180, 180)]
    print(f"Dropped {before - len(combined):,} rows with invalid coordinates")

    #handling duplicate row data
    combined = combined.sort_values(["individual_id", "timestamp"])
    before = len(combined)
    combined = combined.drop_duplicates(subset=["individual_id", "timestamp"])
    print(f"Dropped {before - len(combined):,} duplicate (bird, timestamp) rows")
    combined = combined.reset_index(drop=True)

    #handling for outliers (aka crazy speeds of movement that wouldnt make sense for a stork)
    codes = combined["individual_id"].cat.codes.to_numpy()
    lat = combined["lat"].to_numpy()
    lon = combined["lon"].to_numpy()
    same = np.zeros(len(combined), dtype=bool)
    same[1:] = codes[1:] == codes[:-1]

    prev_lat = np.full(len(combined), np.nan); prev_lat[1:] = lat[:-1]
    prev_lon = np.full(len(combined), np.nan); prev_lon[1:] = lon[:-1]
    dt_hours = (combined["timestamp"].diff().dt.total_seconds() / 3600.0).to_numpy()

    with np.errstate(invalid="ignore", divide="ignore"):
        dist_km = haversine_km(lat, lon, prev_lat, prev_lon)
        valid = same & (dt_hours > 0) & (dt_hours < 24)
        speed = np.where(valid, dist_km / dt_hours, 0.0)
    combined["speed_kmh"] = speed.astype(np.float32)

    bad = speed > MAX_PLAUSIBLE_SPEED_KMH 
    print(f"Flagging {bad.sum():,} rows with implausible speed...")
    combined[bad].to_csv(os.path.join(OUTPUT_DIR, "speed_outliers.csv"), index=False)
    combined = combined[~bad].reset_index(drop=True)

    #thinning to hourly helps trim the 42 million rows the raw data has... it makes my data much easier to manage!
    if THIN_TO_HOURLY:
        before = len(combined)
        combined["_hour"] = combined["timestamp"].dt.floor("h")
        combined = combined.drop_duplicates(subset=["individual_id", "_hour"]).drop(columns="_hour")
        combined = combined.reset_index(drop=True)
        print(f"Thinned to hourly: {before:,} -> {len(combined):,} rows")

    #i segment the seasons based on the bird's year (breeding, migration, wintering, etc.) to visualize their movement data
    month_to_season = {m: s for s, ms in SEASON_MONTHS.items() for m in ms}
    combined["year"] = combined["timestamp"].dt.year.astype(np.int16)
    combined["month"] = combined["timestamp"].dt.month.astype(np.int8)
    combined["season"] = combined["month"].map(month_to_season).fillna("unclassified").astype("category")
    m, y = combined["month"].to_numpy(), combined["year"].to_numpy()
    combined["cycle_year"] = np.where(m >= WINTER_CYCLE_SPLIT_MONTH, y,
                                      np.where(m <= 2, y - 1, y)).astype(np.int16)

    #create the fused dataset CSV
    out_path = os.path.join(OUTPUT_DIR, "cleaned_combined.csv")
    combined.to_csv(out_path, index=False, date_format="%Y-%m-%d %H:%M:%S")   # timestamps are UTC
    print(f"\nSaved cleaned data -> {out_path}")

    #print summary for my final paper stats
    combined["individual_id"] = combined["individual_id"].cat.remove_unused_categories()
    ids = pd.Series(combined["individual_id"].cat.categories)
    study = ids.str.extract(r"^(.*?)__")[0].fillna("(no prefix)")
    L = [f"Individuals: {len(ids)}", f"Total points: {len(combined):,}",
         f"Date range: {combined['timestamp'].min()} -> {combined['timestamp'].max()}",
         "\nBirds per study:", study.value_counts().to_string(),
         "\nPoints per study:",
         combined["individual_id"].astype(str).str.extract(r"^(.*?)__")[0]
         .value_counts().to_string(),
         "\nSeason label counts:", combined["season"].value_counts().to_string(),
         "\nNOTE: usable fidelity transitions come from wintering_sites.py, not from "
         "counting cycle-years here."]
    text = "\n".join(L)
    print("\n" + "=" * 60 + "\n" + text + "\n" + "=" * 60)
    with open(os.path.join(OUTPUT_DIR, "summary_report.txt"), "w") as f:
        f.write(text)

    #create bird trajectory visualization plots - good to see how the birds move using coords
    if MAKE_PLOTS:
        colors = {"breeding": "tab:green", "migration_south": "tab:orange",
                  "winter": "tab:blue", "migration_north": "tab:purple",
                  "unclassified": "gray"}
        for ind_id, g in combined.groupby("individual_id", observed=True):
            fig, ax = plt.subplots(figsize=(7, 6))
            for season, sg in g.groupby("season", observed=True):
                ax.scatter(sg["lon"], sg["lat"], s=4, label=season,
                           color=colors.get(season, "black"), alpha=0.6)
            ax.set_title(f"Individual: {ind_id}")
            ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
            ax.legend(markerscale=3, fontsize=8)
            fig.tight_layout()
            fig.savefig(os.path.join(plot_dir, f"{str(ind_id).replace('/', '_')}.png"), dpi=100)
            plt.close(fig)
        print(f"Saved trajectory plots -> {plot_dir}/")


if __name__ == "__main__":
    main()