"""
data_loader.py
--------------
Fetches and consolidates player statistics from the Brasileirão Série A
via FBref (soccerdata library). Saves local cache to data/raw/.
"""

import pandas as pd
import soccerdata as sd
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

LEAGUE = "BRA-Serie A"


def _fetch_stat(fbref: sd.FBref, stat_type: str) -> pd.DataFrame:
    cache_path = RAW_DIR / f"{stat_type}.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)
    df = fbref.read_player_season_stats(stat_type=stat_type)
    df.to_parquet(cache_path)
    return df


def load_brasileirao_attackers(season: int = 2024) -> pd.DataFrame:
    """
    Returns a consolidated DataFrame of Brasileirão attackers with
    statistics from multiple FBref categories.

    Main columns (per 90 minutes):
        goals_p90, assists_p90, shots_on_target_p90,
        dribbles_p90, pressures_p90, progressive_carries_p90, xg_p90, xa_p90

    Returns
    -------
    pd.DataFrame indexed by (player, team, position) with per-90 features.
    """
    fbref = sd.FBref(leagues=LEAGUE, seasons=season)

    stats_to_fetch = ["standard", "shooting", "passing", "possession", "defense"]
    frames = {}
    for stat in stats_to_fetch:
        try:
            frames[stat] = _fetch_stat(fbref, stat)
        except Exception as e:
            print(f"[WARNING] Failed to fetch '{stat}': {e}")

    df = _merge_stats(frames)
    df = _filter_attackers(df)
    df = _compute_per_90(df)
    return df


def _merge_stats(frames: dict) -> pd.DataFrame:
    base = frames.get("standard", pd.DataFrame())
    for key, df in frames.items():
        if key == "standard":
            continue
        cols_to_add = [c for c in df.columns if c not in base.columns]
        base = base.join(df[cols_to_add], how="left")
    return base


def _filter_attackers(df: pd.DataFrame) -> pd.DataFrame:
    # FBref returns position in the MultiIndex, not as a column
    if "position" in df.index.names:
        mask = df.index.get_level_values("position").str.contains(
            "FW|LW|RW|ST|CF|AM", na=False
        )
        return df[mask]
    # Fallback: position as a regular column
    if "position" in df.columns:
        mask = df["position"].str.contains("FW|LW|RW|ST|CF|AM", na=False)
        return df[mask]
    return df


def _compute_per_90(df: pd.DataFrame) -> pd.DataFrame:
    minutes_col = _find_col(df, ["minutes", "minutes_90s", "min"])
    if minutes_col is None:
        return df

    minutes = df[minutes_col].replace(0, pd.NA)
    per_90_factor = minutes / 90

    raw_cols = {
        "goals": "goals_p90",
        "assists": "assists_p90",
        "shots_on_target": "shots_on_target_p90",
        "dribbles_completed": "dribbles_p90",
        "progressive_carries": "progressive_carries_p90",
        "progressive_passes": "progressive_passes_p90",
        "pressures": "pressures_p90",
        "xg": "xg_p90",
        "xa": "xa_p90",
        "npxg": "npxg_p90",
    }

    for raw, alias in raw_cols.items():
        col = _find_col(df, [raw])
        if col:
            df[alias] = df[col] / per_90_factor

    return df


def _find_col(df: pd.DataFrame, candidates: list) -> str | None:
    for c in candidates:
        matches = [col for col in df.columns if c.lower() in col.lower()]
        if matches:
            return matches[0]
    return None
