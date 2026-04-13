# Soccer Player Performance — Brasileirão Attacker Analysis

Statistical analysis and clustering of Brasileirão Série A attackers using FBref data.  
**Business question:** *Which Brasileirão attackers have a similar playing profile to Vini Jr?*

---

## Overview

This project scrapes player statistics from [FBref](https://fbref.com) via the `soccerdata` library, engineers per-90 features, and applies K-Means clustering to segment attackers by playing style. The final output is a scout report that ranks Brasileirão attackers by cosine similarity to a Vini Jr. reference profile.

---

## Project Structure

```
soccer-player-performance/
├── data/
│   ├── raw/            # Parquet cache from FBref (git-ignored)
│   └── processed/      # Clustering output (git-ignored)
├── notebooks/
│   ├── 01_data_collection.ipynb   # Fetch and cache FBref stats
│   ├── 02_eda.ipynb               # Distributions, correlations, top players
│   ├── 03_clustering.ipynb        # K-Means segmentation and interpretation
│   └── 04_scout_report.ipynb      # Vini Jr similarity ranking + radar chart
├── src/
│   ├── data_loader.py    # FBref scraping, position filtering, per-90 calculation
│   ├── features.py       # Feature selection, imputation, normalization
│   ├── clustering.py     # K-Means, silhouette K selection, cosine similarity
│   └── visualizations.py # Radar chart, PCA scatter, cluster heatmap
├── reports/
│   └── figures/          # Generated plots (git-ignored)
├── requirements.txt
└── .gitignore
```

---

## Methodology

| Step | Technique | Purpose |
|---|---|---|
| Data collection | FBref via `soccerdata` | 5 stat categories per player |
| Feature engineering | Per-90 normalization | Removes playing time bias |
| Preprocessing | StandardScaler + median imputation | Prepares data for clustering |
| K selection | Silhouette score + Elbow method | Finds optimal number of clusters |
| Clustering | K-Means | Segments attackers by playing style |
| Dimensionality reduction | PCA 2D | Visualizes clusters |
| Similarity | Cosine similarity | Ranks players closest to Vini Jr profile |
| Visualization | mplsoccer Radar | Scout report style output |

### Features used (all per 90 minutes)

`goals` · `assists` · `xG` · `xA` · `npxG` · `shots on target` · `dribbles completed` · `progressive carries` · `progressive passes` · `pressures`

---

## Vini Jr. Reference Profile

Vini Jr. plays for Real Madrid and is not in the Brasileirão dataset. His profile is built from FBref La Liga 2023/24 stats and used as an external benchmark:

| Metric | Value/90 |
|---|---|
| Goals | 0.46 |
| Assists | 0.28 |
| xG | 0.35 |
| Dribbles completed | 4.20 |
| Progressive carries | 6.50 |
| Pressures | 14.00 |

---

## Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Launch Jupyter
jupyter notebook notebooks/

# Run notebooks in order
# 01 → 02 → 03 → 04
```

> **Note:** Run each notebook with `Kernel > Restart & Run All` to avoid state issues between cells.

---

## Stack

- **Data:** [soccerdata](https://github.com/probberechts/soccerdata) · pandas · pyarrow
- **ML:** scikit-learn · scipy
- **Visualization:** matplotlib · [mplsoccer](https://mplsoccer.readthedocs.io/) · seaborn
- **Notebook:** Jupyter

---

## Key Outputs

- `reports/figures/distributions.png` — per-90 metric distributions
- `reports/figures/correlation.png` — feature correlation heatmap
- `reports/figures/elbow.png` — K selection curve
- `reports/figures/clusters_pca.png` — attacker clusters in PCA space
- `reports/figures/cluster_heatmap.png` — average profile per cluster
- `reports/figures/similarity_vini_jr.png` — similarity ranking bar chart
- `reports/figures/radar_comparison.png` — scout report radar chart
