"""Algorithme 1 : K-Means, découverte des humeurs musicales."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .config import MOOD_FEATURES, N_MOODS, RANDOM_STATE

MOOD_EMOJIS = {"Fête": "🎉", "Intense": "🔥", "Calme": "😌", "Mélancolie": "🌧️", "Sombre": "🖤"}

# Chaque humeur est décrite par un "score" calculé sur le centroïde standardisé
# (v = valence, e = energy, d = danceability, a = acousticness, t = tempo)
_MOOD_SCORES = {
    "Fête":       lambda v, e, d, a, t: v + d + e,
    "Intense":    lambda v, e, d, a, t: t + e,
    "Calme":      lambda v, e, d, a, t: a - e + v,
    "Mélancolie": lambda v, e, d, a, t: -v - e - d,
    "Sombre":     lambda v, e, d, a, t: e - v - a,
}


def fit_scaler(df: pd.DataFrame) -> StandardScaler:
    return StandardScaler().fit(df[MOOD_FEATURES])


def choose_k(X: np.ndarray, k_range=range(2, 11), sample_size=15000) -> pd.DataFrame:
    """Méthode du coude (inertie) + score de silhouette pour chaque K."""
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(X), size=min(sample_size, len(X)), replace=False)
    Xs = X[idx]
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Xs)
        sil = silhouette_score(Xs, km.labels_, sample_size=min(5000, len(Xs)),
                               random_state=RANDOM_STATE)
        rows.append({"k": k, "inertie": km.inertia_, "silhouette": sil})
    return pd.DataFrame(rows)


def fit_kmeans(X: np.ndarray, k: int = N_MOODS) -> KMeans:
    return KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(X)


def name_clusters(kmeans: KMeans) -> dict:
    """Donne un nom d'humeur à chaque cluster à partir de son centroïde.

    Affectation optimale (algorithme hongrois) : chaque nom est utilisé une seule fois.
    """
    centers = kmeans.cluster_centers_  # déjà standardisés
    names = list(_MOOD_SCORES)
    k = len(centers)
    if k != len(names):
        return {i: f"Humeur {i + 1}" for i in range(k)}
    score = np.array([[_MOOD_SCORES[n](*c) for n in names] for c in centers])
    rows, cols = linear_sum_assignment(-score)
    return {int(r): names[c] for r, c in zip(rows, cols)}


def mood_profiles(df: pd.DataFrame) -> pd.DataFrame:
    """Moyenne des caractéristiques par humeur (pour interpréter les clusters)."""
    prof = df.groupby("mood")[MOOD_FEATURES + ["popularity"]].mean().round(3)
    prof["nb_chansons"] = df["mood"].value_counts()
    prof["taux_hits_%"] = (100 * df.groupby("mood")["hit"].mean()).round(2)
    return prof
