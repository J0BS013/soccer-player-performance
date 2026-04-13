"""
visualizations.py
-----------------
Scout report style visualizations:
  - Comparative radar chart (mplsoccer)
  - Cluster scatter plot (PCA 2D)
  - Cluster profile heatmap
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from mplsoccer import Radar
from pathlib import Path

FIGURES_DIR = Path(__file__).resolve().parents[1] / "reports" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

LABEL_MAP = {
    "goals_p90": "Goals/90",
    "assists_p90": "Assists/90",
    "xg_p90": "xG/90",
    "xa_p90": "xA/90",
    "npxg_p90": "npxG/90",
    "shots_on_target_p90": "Shots on\nTarget/90",
    "dribbles_p90": "Dribbles/90",
    "progressive_carries_p90": "Prog.\nCarries/90",
    "progressive_passes_p90": "Prog.\nPasses/90",
    "pressures_p90": "Pressures/90",
}


def plot_radar(
    df_feat: pd.DataFrame,
    players: list[str],
    title: str = "Scout Report — Profile Comparison",
    save: bool = True,
) -> plt.Figure:
    """
    Radar chart comparing up to 3 players.
    Percentiles are calculated relative to all players in df_feat.
    """
    features = [c for c in df_feat.columns if c in LABEL_MAP]
    if not features:
        raise ValueError("No features with mapped labels found.")

    labels = [LABEL_MAP[f] for f in features]
    low = [0] * len(features)
    high = [100] * len(features)

    radar = Radar(labels, low, high, num_rings=4, ring_width=1, center_circle_radius=1)

    fig, ax = radar.setup_axis()
    fig.set_facecolor("#1a1a2e")
    ax.set_facecolor("#1a1a2e")

    colors = ["#e94560", "#0f3460", "#16213e", "#533483"]
    player_names = df_feat.index.get_level_values(0).tolist()

    for i, target in enumerate(players[:3]):
        idx = _find_idx(player_names, target)
        if idx is None:
            print(f"[WARNING] '{target}' not found, skipping.")
            continue

        percentiles = _calc_percentiles(df_feat[features], idx)
        radar.draw_circles(ax=ax, facecolor="#1a1a2e", edgecolor="#404060")
        _, vertices = radar.draw_radar(
            percentiles,
            ax=ax,
            kwargs_radar={"facecolor": colors[i], "alpha": 0.4},
            kwargs_rings={"facecolor": colors[i], "alpha": 0.1},
        )
        radar.draw_range_labels(ax=ax, fontsize=8, color="#aaaaaa")
        radar.draw_param_labels(ax=ax, fontsize=9, color="white")

    ax.set_title(title, color="white", fontsize=13, pad=20, fontweight="bold")

    legend_patches = [
        mpatches.Patch(color=colors[i], alpha=0.7, label=players[i])
        for i in range(min(len(players), 3))
    ]
    ax.legend(
        handles=legend_patches,
        loc="upper right",
        fontsize=9,
        facecolor="#1a1a2e",
        labelcolor="white",
    )

    if save:
        path = FIGURES_DIR / "radar_comparison.png"
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="#1a1a2e")
        print(f"Radar saved to: {path}")

    return fig


def plot_clusters(
    df_result: pd.DataFrame,
    highlight_player: str | None = None,
    save: bool = True,
) -> plt.Figure:
    """
    Scatter plot of clusters in 2D PCA space.
    Highlights a specific player if provided.
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    fig.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    palette = sns.color_palette("husl", n_colors=df_result["cluster"].nunique())
    cluster_ids = sorted(df_result["cluster"].unique())

    for cid in cluster_ids:
        mask = df_result["cluster"] == cid
        ax.scatter(
            df_result.loc[mask, "pca_x"],
            df_result.loc[mask, "pca_y"],
            color=palette[cid],
            alpha=0.7,
            s=60,
            label=f"Cluster {cid}",
            edgecolors="white",
            linewidths=0.3,
        )

    player_names = df_result.index.get_level_values(0).tolist()
    if highlight_player:
        idx = _find_idx(player_names, highlight_player)
        if idx is not None:
            row = df_result.iloc[idx]
            ax.scatter(
                row["pca_x"],
                row["pca_y"],
                color="gold",
                s=250,
                zorder=5,
                edgecolors="white",
                linewidths=1.5,
                label=player_names[idx],
            )
            ax.annotate(
                player_names[idx],
                (row["pca_x"], row["pca_y"]),
                textcoords="offset points",
                xytext=(10, 5),
                color="gold",
                fontsize=9,
                fontweight="bold",
            )

    ax.set_xlabel("PC1", color="white", fontsize=10)
    ax.set_ylabel("PC2", color="white", fontsize=10)
    ax.set_title(
        "Attacker Clustering — Brasileirão\n(PCA 2D space)",
        color="white",
        fontsize=13,
        fontweight="bold",
    )
    ax.tick_params(colors="#aaaaaa")
    for spine in ax.spines.values():
        spine.set_edgecolor("#404060")

    legend = ax.legend(facecolor="#1a1a2e", labelcolor="white", fontsize=9)
    legend.get_frame().set_edgecolor("#404060")

    if save:
        path = FIGURES_DIR / "clusters_pca.png"
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="#1a1a2e")
        print(f"Cluster plot saved to: {path}")

    return fig


def plot_cluster_heatmap(
    df_result: pd.DataFrame,
    features: list[str] | None = None,
    save: bool = True,
) -> plt.Figure:
    """Heatmap of mean feature values per cluster (average cluster profile)."""
    feat_cols = features or [c for c in df_result.columns if c in LABEL_MAP]
    cluster_profile = df_result.groupby("cluster")[feat_cols].mean()
    cluster_profile.columns = [LABEL_MAP.get(c, c) for c in feat_cols]

    fig, ax = plt.subplots(figsize=(12, 5))
    sns.heatmap(
        cluster_profile,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        ax=ax,
        linewidths=0.5,
        cbar_kws={"label": "Average per /90"},
    )
    ax.set_title("Average Profile per Cluster", fontsize=13, fontweight="bold", pad=15)
    ax.set_ylabel("Cluster")

    if save:
        path = FIGURES_DIR / "cluster_heatmap.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Heatmap saved to: {path}")

    return fig


def _find_idx(names: list, target: str) -> int | None:
    target_lower = target.lower()
    for i, name in enumerate(names):
        if target_lower in name.lower():
            return i
    return None


def _calc_percentiles(df: pd.DataFrame, idx: int) -> list[float]:
    values = df.values
    row = values[idx]
    percentiles = []
    for j, val in enumerate(row):
        col_vals = values[:, j]
        pct = (col_vals < val).sum() / len(col_vals) * 100
        percentiles.append(round(pct, 1))
    return percentiles
