"""
Author: Olivia BenAoumeur
CINF 625 Final Project

Preprocessing for White Stork behavioral state classification.
Reads cleaned_combined.csv, splits each bird's track into gap-free segments,
computes movement features within each segment, assigns heuristic labels,
and writes a tabular dataset.

imports controlled by uv virtual environment. 
To run in terminal: 
uv sync
uv run python behavior_features.py
"""

import os
import numpy as np
import pandas as pd


OUTPUT_DIR = "/Users/bluet/white-storks/fall2026/outputs_pooled"
CLEANED_CSV = os.path.join(OUTPUT_DIR, "cleaned_combined.csv")
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "behavioral_features.csv")

EARTH_R_KM = 6371.0 #approx. radius of earth
MAX_GAP_H = 3.0 #a gap larger than this starts a new segment
MIN_SEG = 8 #segments shorter than this are discarded
WINDOW = 6 #rolling window in FIXES (≈ hours only if sampling is hourly)
SLOW_KMH, FAST_KMH = 2.0, 15.0
MAX_SPEED_KMH = 100.0 #speeds above this are treated as GPS errors


def haversine_km(lat1, lon1, lat2, lon2):
    """
    calculating distance on earth using a formula that accounts for the Earth's radius being spherical; helpful for birds
    migrating large distances

    Resource: https://en.wikipedia.org/wiki/Haversine_formula
    """
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_R_KM * np.arcsin(np.sqrt(a))


def calculate_bearing(lat1, lon1, lat2, lon2):
    """
    Compass bearing from point 1 to point 2, in radians.
    
    """
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    x = np.sin(dlon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    return np.arctan2(x, y)


def process_segment(seg):
    """
    Movement features for one gap-free segment of one bird (sorted by time).
    """
    seg = seg.copy()
    lat = seg["lat"].to_numpy()
    lon = seg["lon"].to_numpy()
    n = len(seg)

    #step length / time / speed to the NEXT fix; last row has no next fix becomes NaN
    steps = np.full(n, np.nan)
    steps[:-1] = haversine_km(lat[:-1], lon[:-1], lat[1:], lon[1:])

    dt_h = seg["timestamp"].diff().dt.total_seconds().shift(-1).to_numpy(dtype=float) / 3600
    dt_h[dt_h <= 0] = np.nan
    speed = steps / dt_h

    #turning angle at each fix = wrapped change in heading, in [0, pi]
    bearings = np.full(n, np.nan)
    bearings[:-1] = calculate_bearing(lat[:-1], lon[:-1], lat[1:], lon[1:])
    turn = np.full(n, np.nan)
    d = np.diff(bearings[:-1])
    turn[1:-1] = np.abs((d + np.pi) % (2 * np.pi) - np.pi)

    seg["step_km"] = steps
    seg["speed_kmh"] = speed
    seg["turn_angle"] = turn

    #rolling features (centered, row-based, within the segment only)
    roll = lambda s: s.rolling(window=WINDOW, min_periods=3, center=True)
    seg["rolling_speed_mean"] = roll(seg["speed_kmh"]).mean()
    seg["rolling_speed_std"] = roll(seg["speed_kmh"]).std()
    seg["rolling_step_sum"] = roll(seg["step_km"]).sum()

    #path straightness: net displacement i-3 becomes i+3 over distance travelled
    net = haversine_km(seg["lat"].shift(3), seg["lon"].shift(3),
                       seg["lat"].shift(-3), seg["lon"].shift(-3))
    seg["straightness"] = (net / seg["rolling_step_sum"].replace(0, np.nan)).clip(0, 1)

    #approximate local solar hour (UTC hour + longitude / 15), encoded cyclically
    ts = seg["timestamp"]
    solar_hr = (ts.dt.hour + ts.dt.minute / 60 + seg["lon"] / 15) % 24
    seg["hour_sin"] = np.sin(2 * np.pi * solar_hr / 24)
    seg["hour_cos"] = np.cos(2 * np.pi * solar_hr / 24)

    #create heuristic labels (NaN speed: -1, dropped later) 
    seg["behavior_state"] = np.select(
        [speed < SLOW_KMH, (speed >= SLOW_KMH) & (speed < FAST_KMH), speed >= FAST_KMH],
        [0, 1, 2], default=-1)
    return seg


def process_bird(group):
    group = group.sort_values("timestamp").drop_duplicates("timestamp")
    dt_prev_h = group["timestamp"].diff().dt.total_seconds() / 3600
    seg_id = (dt_prev_h > MAX_GAP_H).cumsum()
    out = [process_segment(s) for _, s in group.groupby(seg_id) if len(s) >= MIN_SEG]
    return pd.concat(out) if out else None


def main():
    print(f"Loading cleaned data from {CLEANED_CSV}...")
    df = pd.read_csv(CLEANED_CSV, low_memory=False)
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="mixed", errors="coerce", utc=True)
    df = df.dropna(subset=["timestamp", "lat", "lon", "individual_id"])

    print(f"Processing {df['individual_id'].nunique()} individuals...")
    parts = [r for _, g in df.groupby("individual_id") if (r := process_bird(g)) is not None]
    final_df = pd.concat(parts, ignore_index=True)

    print(f"Rows before dropping unlabeled/NaN-feature rows: {len(final_df):,}")
    feature_cols = [
        "individual_id", "timestamp", "lat", "lon",
        "step_km", "speed_kmh", "turn_angle",
        "rolling_speed_mean", "rolling_speed_std", "rolling_step_sum",
        "straightness", "hour_sin", "hour_cos", "behavior_state",
    ]
    final_df = final_df[final_df["behavior_state"] >= 0][feature_cols]
    # drop physically implausible ground speeds (GPS errors)... white storks rarely exceed ~100 km/h so anything above that is crazy/outlier
    final_df = final_df[final_df["speed_kmh"] < MAX_SPEED_KMH]
    final_df = final_df.replace([np.inf, -np.inf], np.nan).dropna(subset=feature_cols)

    final_df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved to {OUTPUT_CSV}")
    print(f"Total rows ready for modeling: {len(final_df):,}")
    print("\nClass distribution:")
    print(final_df["behavior_state"].value_counts().sort_index().rename({
        0: "Class 0 (Stationary/Foraging)",
        1: "Class 1 (Local Movement)",
        2: "Class 2 (Active Flight/Migration)", 
    }))


if __name__ == "__main__":
    main()