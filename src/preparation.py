"""Étape 1 : chargement et nettoyage du dataset Spotify Tracks."""
import pandas as pd

from .config import DATA_PATH, HIT_THRESHOLD, MOOD_FEATURES, HIT_FEATURES


def load_raw(path=DATA_PATH) -> pd.DataFrame:
    """Charge le CSV brut téléchargé depuis Kaggle."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset introuvable : {path}\n"
            "Téléchargez 'dataset.csv' depuis Kaggle (Spotify Tracks Dataset) "
            "et placez-le dans le dossier data/."
        )
    df = pd.read_csv(path)
    return df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Nettoie les données et retourne UNE ligne par chanson.

    - supprime les lignes incomplètes
    - une même chanson apparaît dans plusieurs genres : on garde une seule ligne
      par track_id et on conserve la liste de tous ses genres
    - ajoute la cible HIT (popularité >= seuil)
    """
    df = raw.dropna(subset=["track_id", "track_name", "artists"] + MOOD_FEATURES).copy()
    df["explicit"] = df["explicit"].astype(int)

    genres = df.groupby("track_id")["track_genre"].apply(lambda g: sorted(set(g)))
    df = df.drop_duplicates(subset="track_id", keep="first").copy()
    df["all_genres"] = df["track_id"].map(genres).apply(", ".join)

    # Certaines chansons existent en plusieurs versions (single, album...) :
    # on garde la plus populaire pour un même titre + artiste
    df = (df.sort_values("popularity", ascending=False)
            .drop_duplicates(subset=["track_name", "artists"], keep="first"))

    df = df[df["tempo"] > 0]  # tempo nul = valeur aberrante
    df["hit"] = (df["popularity"] >= HIT_THRESHOLD).astype(int)
    df["main_artist"] = df["artists"].str.split(";").str[0]
    return df.reset_index(drop=True)


def summary(df: pd.DataFrame) -> dict:
    return {
        "nb_chansons": int(len(df)),
        "nb_artistes": int(df["main_artist"].nunique()),
        "nb_genres": int(df["track_genre"].nunique()),
        "taux_hits_%": round(100 * df["hit"].mean(), 2),
        "colonnes_utilisees": sorted(set(MOOD_FEATURES + HIT_FEATURES)),
    }
