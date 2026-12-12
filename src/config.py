"""Paramètres globaux du projet MoodPlaylist."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "dataset.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RANDOM_STATE = 42

# Caractéristiques audio utilisées pour définir l'humeur (K-Means) et la similarité (KNN)
MOOD_FEATURES = ["valence", "energy", "danceability", "acousticness", "tempo"]

# Caractéristiques utilisées pour prédire un hit (Random Forest)
HIT_FEATURES = [
    "danceability", "energy", "valence", "acousticness", "speechiness",
    "instrumentalness", "liveness", "loudness", "tempo", "duration_ms",
    "explicit", "mode", "key", "time_signature",
]

# Une chanson est un "hit" si sa popularité (0-100) est >= à ce seuil
HIT_THRESHOLD = 70

# Nombre d'humeurs (choisi avec la méthode du coude + silhouette, voir reports/)
N_MOODS = 5

# Variables discrétisées pour les règles d'association (Apriori)
APRIORI_FEATURES = ["danceability", "energy", "valence", "acousticness", "speechiness", "tempo"]
