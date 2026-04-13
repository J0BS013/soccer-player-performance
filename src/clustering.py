"""
clustering.py
-------------
K-Means on normalized attacker features.
Includes:
  - automatic K selection via silhouette score
  - 2D PCA for visualization
  - cosine similarity search for players most similar to a target (e.g. Vini Jr)
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity


def select_best_k(X: np.ndarray, k_range: range = range(2, 9)) -> int:
    """Picks the K with the highest average silhouette score."""
    scores = {}
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        scores[k] = silhouette_score(X, labels)
    best_k = max(scores, key=scores.get)
    print(f"Silhouette scores: {scores}")
    print(f"Best K: {best_k} (score={scores[best_k]:.3f})")
    return best_k


def cluster_players(
    df_feat: pd.DataFrame,
    X: np.ndarray,
    k: int | None = None,
) -> pd.DataFrame:
    """
    Runs K-Means and returns df_feat with a 'cluster' column and PCA coordinates.

    Parameters
    ----------
    df_feat : feature DataFrame (output of build_feature_matrix)
    X       : normalized array
    k       : number of clusters. If None, selected automatically.

    Returns
    -------
    df_result : df_feat + columns 'cluster', 'pca_x', 'pca_y'
    """
    if k is None:
        k = select_best_k(X)

    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)

    df_result = df_feat.copy()
    df_result["cluster"] = labels
    df_result["pca_x"] = coords[:, 0]
    df_result["pca_y"] = coords[:, 1]

    variance = pca.explained_variance_ratio_ * 100
    print(f"PCA explained variance: PC1={variance[0]:.1f}%, PC2={variance[1]:.1f}%")

    return df_result, km


def find_similar_players(
    df_feat: pd.DataFrame,
    X: np.ndarray,
    target_player: str,
    top_n: int = 5,
) -> pd.DataFrame:
    """
    Returns the N players most similar to the target by cosine similarity.

    Parameters
    ----------
    target_player : player name (level 0 of the MultiIndex, e.g. 'Vinícius Júnior')
    """
    player_names = df_feat.index.get_level_values(0).tolist()

    target_idx = _find_player_index(player_names, target_player)
    if target_idx is None:
        raise ValueError(
            f"Player '{target_player}' not found.\n"
            f"Available names (sample): {player_names[:20]}"
        )

    sim_matrix = cosine_similarity(X)
    similarities = sim_matrix[target_idx]

    indices = np.argsort(similarities)[::-1]
    indices = [i for i in indices if i != target_idx][: top_n]

    result = df_feat.iloc[indices].copy()
    result["similarity"] = similarities[indices]
    result["similarity_pct"] = (result["similarity"] * 100).round(1)

    print(f"\nPlayers most similar to '{player_names[target_idx]}':")
    print(result[["similarity_pct"]].to_string())

    return result


def _find_player_index(names: list, target: str) -> int | None:
    target_lower = target.lower()
    for i, name in enumerate(names):
        if target_lower in name.lower():
            return i
    return None
