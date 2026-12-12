"""Algorithme 4 : Apriori, règles d'association.

Usage 1 : "recette d'un hit" -> chaque chanson devient un panier de caractéristiques
Usage 2 : "ADN des genres"   -> chaque artiste devient un panier de genres
"""
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

from .config import APRIORI_FEATURES

LEVELS = ["faible", "moyen", "haut"]


# ---------------------------------------------------------------- discrétisation
def tercile_edges(df: pd.DataFrame) -> dict:
    """Seuils qui coupent chaque variable en 3 groupes de même taille."""
    return {f: [float(df[f].quantile(1 / 3)), float(df[f].quantile(2 / 3))]
            for f in APRIORI_FEATURES}


def level(value: float, edges) -> str:
    if value <= edges[0]:
        return "faible"
    return "moyen" if value <= edges[1] else "haut"


def song_items(song: dict, edges: dict) -> set:
    """Transforme une chanson (valeurs numériques) en panier d'items."""
    items = {f"{f}={level(song[f], edges[f])}" for f in APRIORI_FEATURES}
    items.add(f"explicit={'oui' if song['explicit'] else 'non'}")
    if "mood" in song:
        items.add(f"humeur={song['mood']}")
    return items


def song_transactions(df: pd.DataFrame, edges: dict) -> pd.DataFrame:
    """Table transactionnelle (une ligne = une chanson, une colonne = un item)."""
    cols = {}
    for f in APRIORI_FEATURES:
        lv = df[f].apply(lambda v, e=edges[f]: level(v, e))
        for l in LEVELS:
            cols[f"{f}={l}"] = lv == l
    cols["explicit=oui"] = df["explicit"] == 1
    cols["explicit=non"] = df["explicit"] == 0
    for m in df["mood"].unique():
        cols[f"humeur={m}"] = df["mood"] == m
    cols["HIT"] = df["hit"] == 1
    return pd.DataFrame(cols)


def _rules(trans: pd.DataFrame, min_support: float, max_len: int, min_lift: float):
    freq = apriori(trans, min_support=min_support, use_colnames=True, max_len=max_len)
    if freq.empty:
        return pd.DataFrame(), freq
    rules = association_rules(freq, num_itemsets=len(trans), metric="lift",
                              min_threshold=min_lift)
    return rules, freq


def _fmt(s) -> str:
    return ", ".join(sorted(s))


def hit_rules(trans: pd.DataFrame, min_support=0.005, max_len=4) -> pd.DataFrame:
    """Règles {caractéristiques} -> {HIT}, triées par lift."""
    rules, _ = _rules(trans, min_support, max_len, min_lift=1.0)
    if rules.empty:
        return rules
    rules = rules[rules["consequents"] == frozenset({"HIT"})]
    rules = rules[~rules["antecedents"].apply(lambda a: "HIT" in a)]
    return _clean(_prune(rules))


def mood_rules(trans: pd.DataFrame, min_support=0.02, max_len=3) -> pd.DataFrame:
    """Règles {caractéristiques} -> {humeur=...} : décrivent chaque humeur."""
    rules, _ = _rules(trans.drop(columns="HIT"), min_support, max_len, min_lift=1.5)
    if rules.empty:
        return rules
    rules = rules[rules["consequents"].apply(
        lambda c: len(c) == 1 and next(iter(c)).startswith("humeur="))]
    rules = rules[~rules["antecedents"].apply(lambda a: any(i.startswith("humeur=") for i in a))]
    return _clean(rules[rules["confidence"] >= 0.6])


def _prune(rules: pd.DataFrame) -> pd.DataFrame:
    """Supprime les règles redondantes : une règle plus longue n'est gardée que si
    elle est plus fiable (confiance plus élevée) que toutes ses versions plus courtes."""
    rules = rules.sort_values("antecedents", key=lambda s: s.apply(len))
    kept = []
    for _, r in rules.iterrows():
        if all(not (k["antecedents"] < r["antecedents"]) or r["confidence"] > k["confidence"] * 1.05
               for k in kept):
            kept.append(r)
    return pd.DataFrame(kept)


def _clean(rules: pd.DataFrame) -> pd.DataFrame:
    out = rules[["antecedents", "consequents", "support", "confidence", "lift"]].copy()
    out["antecedents_set"] = out["antecedents"].apply(lambda s: sorted(s))
    out["antecedents"] = out["antecedents"].apply(_fmt)
    out["consequents"] = out["consequents"].apply(_fmt)
    out = out.round({"support": 4, "confidence": 3, "lift": 2})
    return out.sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)


def explain_song(items: set, rules: pd.DataFrame, top: int = 3) -> pd.DataFrame:
    """Règles de hit dont TOUTES les conditions sont vérifiées par la chanson."""
    if rules.empty:
        return rules
    ok = rules["antecedents_set"].apply(lambda a: set(a) <= items)
    return rules[ok].head(top)


# ---------------------------------------------------------------- ADN des genres
def artist_genre_transactions(raw: pd.DataFrame) -> pd.DataFrame:
    """Une ligne = un artiste, une colonne = un genre (True s'il y joue).
    On utilise les données BRUTES (avant suppression des doublons), car c'est
    justement le fait qu'un titre apparaisse dans plusieurs genres qui nous intéresse."""
    pairs = (raw[["artists", "track_genre"]].dropna()
             .assign(artist=lambda d: d["artists"].str.split(";"))
             .explode("artist"))
    baskets = pairs.groupby("artist")["track_genre"].apply(set)
    baskets = baskets[baskets.apply(len) >= 2]  # les artistes multi-genres
    genres = sorted(set().union(*baskets))
    return pd.DataFrame([{g: g in b for g in genres} for b in baskets], index=baskets.index)


def genre_rules(trans: pd.DataFrame, min_support=0.004, min_conf=0.3, min_lift=2.0):
    rules, _ = _rules(trans, min_support, max_len=2, min_lift=min_lift)
    if rules.empty:
        return rules
    return _clean(rules[rules["confidence"] >= min_conf])
