"""Algorithme 2 : KNN (k plus proches voisins), recommandation de chansons similaires."""
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from .config import RANDOM_STATE


def fit_knn(X: np.ndarray) -> NearestNeighbors:
    """Distance cosinus : deux chansons sont proches si leurs profils audio
    ont la même "forme" (même équilibre énergie / joie / danse...)."""
    return NearestNeighbors(metric="cosine", algorithm="brute").fit(X)


def _diversify(cands: pd.DataFrame, n: int, max_per_artist: int = 2) -> pd.DataFrame:
    """Limite le nombre de titres d'un même artiste pour une playlist variée."""
    cands = cands.drop_duplicates(subset=["track_name", "main_artist"])
    counts = cands.groupby("main_artist").cumcount()
    return cands[counts < max_per_artist].head(n)


def similar_tracks(df, X, knn, track_idx: int, n: int = 10, same_mood: bool = True):
    """Retourne les n chansons les plus proches de la chanson track_idx."""
    dist, idx = knn.kneighbors(X[track_idx:track_idx + 1], n_neighbors=min(n * 10, len(df)))
    res = df.iloc[idx[0]].copy()
    res["similarite_%"] = (100 * (1 - dist[0])).round(1)
    res = res[res.index != track_idx]
    res = res[res["track_name"] != df.loc[track_idx, "track_name"]]
    if same_mood:
        res = res[res["mood"] == df.loc[track_idx, "mood"]]
    return _diversify(res, n)


def mood_playlist(df, X, kmeans, mood_id: int, n: int = 20, min_popularity: int = 40,
                  seed: int = RANDOM_STATE):
    """Playlist d'une humeur : chansons typiques (proches du centroïde) et connues."""
    mask = (df["mood_id"] == mood_id).to_numpy()
    dist = np.linalg.norm(X[mask] - kmeans.cluster_centers_[mood_id], axis=1)
    cands = df[mask].assign(distance=dist)
    cands = cands[cands["popularity"] >= min_popularity].nsmallest(n * 15, "distance")
    cands = cands.sample(frac=1, random_state=seed)  # varier la playlist à chaque clic
    return _diversify(cands, n)


def evaluate_genre_coherence(df, X, knn, n_queries=500, k=10) -> dict:
    """Évaluation : part des voisins qui partagent au moins un genre avec la chanson
    de départ, comparée à des chansons tirées au hasard (référence)."""
    rng = np.random.default_rng(RANDOM_STATE)
    queries = rng.choice(len(df), size=min(n_queries, len(df)), replace=False)
    genres = df["all_genres"].str.split(", ").apply(set).to_numpy()
    _, idx = knn.kneighbors(X[queries], n_neighbors=k + 1)
    knn_hits, rnd_hits = [], []
    for q, neigh in zip(queries, idx):
        neigh = [j for j in neigh if j != q][:k]
        knn_hits.append(np.mean([bool(genres[q] & genres[j]) for j in neigh]))
        rand = rng.choice(len(df), size=k, replace=False)
        rnd_hits.append(np.mean([bool(genres[q] & genres[j]) for j in rand]))
    return {
        "knn_meme_genre_%": round(100 * float(np.mean(knn_hits)), 2),
        "hasard_meme_genre_%": round(100 * float(np.mean(rnd_hits)), 2),
    }
