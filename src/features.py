"""
features.py
-----------
Feature engineering for player clustering.
Selects relevant columns, imputes missing values, and normalizes (StandardScaler).
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# Features that define an attacker's offensive profile
ATTACKER_FEATURES = [
    "goals_p90",
    "assists_p90",
    "xg_p90",
    "xa_p90",
    "npxg_p90",
    "shots_on_target_p90",
    "dribbles_p90",
    "progressive_carries_p90",
    "progressive_passes_p90",
    "pressures_p90",
]

MIN_MINUTES = 450  # ~5 full matches


def build_feature_matrix(
    df: pd.DataFrame,
    features: list = ATTACKER_FEATURES,
    min_minutes: int = MIN_MINUTES,
) -> tuple[pd.DataFrame, np.ndarray, StandardScaler]:
    """
    Filters players with sufficient minutes, selects features, and normalizes.

    Returns
    -------
    df_filtered : filtered DataFrame with feature columns
    X_scaled    : normalized numpy array (ready for sklearn)
    scaler      : fitted StandardScaler (for inverse transform if needed)
    """
    minutes_col = _find_minutes_col(df)
    if minutes_col:
        df = df[df[minutes_col] >= min_minutes].copy()

    available = [f for f in features if f in df.columns]
    if not available:
        raise ValueError(
            f"No features available. Expected: {features}\n"
            f"DataFrame columns: {list(df.columns)}"
        )

    df_feat = df[available].copy()
    df_feat = df_feat.fillna(df_feat.median(numeric_only=True))

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_feat)

    return df_feat, X_scaled, scaler


def _find_minutes_col(df: pd.DataFrame) -> str | None:
    for c in df.columns:
        if "minute" in c.lower() or c.lower() == "min":
            return c
    return None


def describe_profile(df_feat: pd.DataFrame, player_name: str) -> pd.Series:
    """Returns a player's percentile profile relative to the full group."""
    if player_name not in df_feat.index.get_level_values(0):
        raise ValueError(f"Player '{player_name}' not found in DataFrame.")
    row = df_feat.xs(player_name, level=0)
    percentiles = df_feat.rank(pct=True) * 100
    return percentiles.xs(player_name, level=0).iloc[0]
