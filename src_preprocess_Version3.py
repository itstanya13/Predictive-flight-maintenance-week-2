"""
Preprocessing utilities for predictive flight maintenance.

Day 2: Added per-flight rolling/aggregate feature engineering:
- rolling means/std over a recent window (by number of rows)
- first differences (delta) to capture trends
- these are computed per flight_id ordered by timestamp

The build_X_y function now accepts an optional roll_window argument
so you can control how many recent rows are used for rolling aggregates.

Existing simple_features() is preserved and used as base features.
"""
from typing import Tuple, List
import pandas as pd
from sklearn.model_selection import train_test_split

# Base numeric features that were used originally
FEATURE_COLS = ["engine_rpm", "oil_temp", "vibration", "altitude"]

# Rolling source columns to produce aggregates for
ROLL_SOURCE_COLS = ["engine_rpm", "oil_temp", "vibration"]

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df

def simple_features(df: pd.DataFrame) -> pd.DataFrame:
    # Basic numeric features and simple interactions
    out = df.copy()
    out["rpm_oil_ratio"] = out["engine_rpm"] / (out["oil_temp"] + 1e-6)
    out["vib_times_temp"] = out["vibration"] * out["oil_temp"]
    return out

def _compute_rolling_for_group(gr: pd.DataFrame, window: int) -> pd.DataFrame:
    # gr must be sorted by timestamp
    gr = gr.sort_values("timestamp").copy()
    for col in ROLL_SOURCE_COLS:
        # rolling mean/std using number of rows (min_periods=1 so first rows are populated)
        gr[f"{col}_roll_mean_{window}"] = gr[col].rolling(window=window, min_periods=1).mean()
        gr[f"{col}_roll_std_{window}"] = gr[col].rolling(window=window, min_periods=1).std().fillna(0.0)
        # short-term trend: delta from previous value
        gr[f"{col}_diff"] = gr[col].diff().fillna(0.0)
        # relative change (percent)
        gr[f"{col}_pct_change"] = gr[col].pct_change().fillna(0.0)
    # Count of records seen so far for this flight (1-indexed)
    gr["records_so_far"] = range(1, len(gr) + 1)
    return gr

def rolling_features(df: pd.DataFrame, roll_window: int = 3) -> pd.DataFrame:
    """
    Compute per-flight rolling features.

    Parameters
    - df: DataFrame with at least ['flight_id', 'timestamp'] and ROLL_SOURCE_COLS
    - roll_window: int number of rows to use for rolling aggregates

    Returns
    - DataFrame with new rolling feature columns appended
    """
    if "flight_id" not in df.columns:
        # If records are not grouped by flight, compute global rolling (single group)
        df_sorted = df.sort_values("timestamp").copy()
        return _compute_rolling_for_group(df_sorted, roll_window)

    grouped = df.groupby("flight_id", group_keys=False)
    out = grouped.apply(lambda g: _compute_rolling_for_group(g, roll_window))
    # preserve original order
    out = out.sort_index()
    return out

def build_X_y(df: pd.DataFrame, roll_window: int = 3) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Build features X and target y.

    Adds:
    - simple_features
    - rolling_features computed per flight (window = roll_window)
    """
    df = simple_features(df)
    df = rolling_features(df, roll_window=roll_window)

    # Construct list of rolling feature column names we created
    rolling_cols: List[str] = []
    for col in ROLL_SOURCE_COLS:
        rolling_cols += [
            f"{col}_roll_mean_{roll_window}",
            f"{col}_roll_std_{roll_window}",
            f"{col}_diff",
            f"{col}_pct_change",
        ]
    # Add records_so_far feature
    rolling_cols += ["records_so_far"]

    X = df[FEATURE_COLS + ["rpm_oil_ratio", "vib_times_temp"] + rolling_cols]
    y = df["failure"]
    return X, y

def train_test_split_df(X, y, test_size=0.2, random_state=42):
    return train_test_split(X, y, test_size=test_size, random_state=random_state)