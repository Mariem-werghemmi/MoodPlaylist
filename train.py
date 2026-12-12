"""Lance tout le pipeline Data Mining et sauvegarde modèles, résultats et graphiques.

Usage :  python train.py            (dataset complet)
         python train.py --fast     (échantillon de 20 000 chansons pour tester vite)
"""
import argparse
import json
import sys
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sklearn.decomposition import PCA

from src import association, clustering, prediction, recommandation
from src.config import (FIGURES_DIR, MODELS_DIR, MOOD_FEATURES, N_MOODS, RANDOM_STATE,
                        REPORTS_DIR)
from src.preparation import clean, load_raw, summary

MOOD_COLORS = {"Fête": "#e8590c", "Intense": "#c92a2a", "Calme": "#2b8a3e",
               "Mélancolie": "#364fc7", "Sombre": "#495057"}


if hasattr(sys.stdout, "reconfigure"):  # accents corrects dans la console Windows
    sys.stdout.reconfigure(encoding="utf-8")


def step(title):
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def savefig(name):
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / name, dpi=130)
    plt.close()
    print(f"  -> figure : reports/figures/{name}")


def main(fast: bool):
    t0 = time.time()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    metrics = {}

    # ------------------------------------------------------------ 1. Préparation
    step("1. Chargement et nettoyage")
    raw = load_raw()
    if fast:
        raw = raw.sample(n=min(20000, len(raw)), random_state=RANDOM_STATE)
    df = clean(raw)
    metrics["donnees"] = {"lignes_brutes": int(len(raw)), **summary(df)}
    print(json.dumps(metrics["donnees"], indent=2, ensure_ascii=False))

    # ------------------------------------------------------------ 2. K-Means
    step("2. K-Means : découverte des humeurs")
    scaler = clustering.fit_scaler(df)
    X = scaler.transform(df[MOOD_FEATURES])

    k_table = clustering.choose_k(X)
    k_table.to_csv(REPORTS_DIR / "kmeans_choix_k.csv", index=False)
    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.plot(k_table["k"], k_table["inertie"], "o-", color="#364fc7")
    ax1.set_xlabel("Nombre de clusters K"); ax1.set_ylabel("Inertie (coude)", color="#364fc7")
    ax2 = ax1.twinx()
    ax2.plot(k_table["k"], k_table["silhouette"], "s--", color="#e8590c")
    ax2.set_ylabel("Score de silhouette", color="#e8590c")
    ax1.axvline(N_MOODS, color="grey", ls=":")
    ax1.set_title("Choix du nombre d'humeurs K")
    savefig("01_kmeans_choix_k.png")

    kmeans = clustering.fit_kmeans(X, N_MOODS)
    names = clustering.name_clusters(kmeans)
    df["mood_id"] = kmeans.labels_
    df["mood"] = df["mood_id"].map(names)
    profiles = clustering.mood_profiles(df)
    profiles.to_csv(REPORTS_DIR / "humeurs_profils.csv")
    sil = k_table.loc[k_table["k"] == N_MOODS, "silhouette"].iloc[0]
    metrics["kmeans"] = {"k": N_MOODS, "silhouette": round(float(sil), 4),
                         "humeurs": {n: int(c) for n, c in df["mood"].value_counts().items()}}
    print(profiles)

    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(X)
    sample = np.random.default_rng(RANDOM_STATE).choice(len(df), min(6000, len(df)), replace=False)
    P = pca.transform(X[sample])
    plt.figure(figsize=(8, 6))
    for m in names.values():
        sel = df["mood"].to_numpy()[sample] == m
        plt.scatter(P[sel, 0], P[sel, 1], s=6, alpha=0.5, label=m, color=MOOD_COLORS.get(m))
    plt.legend(markerscale=3); plt.xlabel("Composante principale 1"); plt.ylabel("Composante principale 2")
    plt.title("Carte des humeurs (projection ACP)")
    savefig("02_carte_humeurs_acp.png")

    norm = (profiles[MOOD_FEATURES] - df[MOOD_FEATURES].min()) / (df[MOOD_FEATURES].max() - df[MOOD_FEATURES].min())
    plt.figure(figsize=(8, 4))
    plt.imshow(norm.to_numpy(), cmap="YlOrRd", aspect="auto", vmin=0, vmax=1)
    plt.xticks(range(len(MOOD_FEATURES)), MOOD_FEATURES); plt.yticks(range(len(norm)), norm.index)
    for i in range(norm.shape[0]):
        for j in range(norm.shape[1]):
            plt.text(j, i, f"{profiles[MOOD_FEATURES].iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    plt.colorbar(label="valeur normalisée"); plt.title("Profil moyen de chaque humeur")
    savefig("03_profils_humeurs.png")

    # ------------------------------------------------------------ 3. KNN
    step("3. KNN : recommandation de chansons similaires")
    knn = recommandation.fit_knn(X)
    metrics["knn"] = recommandation.evaluate_genre_coherence(df, X, knn)
    print(metrics["knn"])
    demo = int(df["popularity"].idxmax())
    print(f"Exemple — chansons proches de « {df.loc[demo, 'track_name']} » "
          f"({df.loc[demo, 'main_artist']}) :")
    print(recommandation.similar_tracks(df, X, knn, demo, n=5)[
        ["track_name", "main_artist", "mood", "similarite_%"]].to_string(index=False))

    # ------------------------------------------------------------ 4. Random Forest
    step("4. Random Forest : prédire un hit")
    rf, results, cm = prediction.train_and_evaluate(df)
    results.to_csv(REPORTS_DIR / "prediction_resultats.csv", index=False)
    metrics["prediction"] = results.to_dict(orient="records")
    print(results.to_string(index=False))
    importance = prediction.feature_importance(rf)
    importance.to_csv(REPORTS_DIR / "prediction_importance_variables.csv", header=["importance"])

    plt.figure(figsize=(4.5, 4))
    plt.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.xticks([0, 1], ["Pas hit", "Hit"]); plt.yticks([0, 1], ["Pas hit", "Hit"])
    plt.xlabel("Prédit"); plt.ylabel("Réel"); plt.title("Matrice de confusion — Random Forest")
    savefig("04_matrice_confusion.png")

    plt.figure(figsize=(7, 5))
    importance.sort_values().plot.barh(color="#364fc7")
    plt.title("Importance des variables pour prédire un hit")
    savefig("05_importance_variables.png")

    # ------------------------------------------------------------ 5. Apriori
    step("5. Apriori : règles d'association")
    edges = association.tercile_edges(df)
    trans = association.song_transactions(df, edges)
    r_hit = association.hit_rules(trans)
    r_mood = association.mood_rules(trans)
    g_trans = association.artist_genre_transactions(raw)
    r_genre = association.genre_rules(g_trans)
    for name, r in [("regles_hit", r_hit), ("regles_humeur", r_mood), ("regles_genres", r_genre)]:
        if not r.empty:
            r.drop(columns="antecedents_set").to_csv(REPORTS_DIR / f"{name}.csv", index=False)
    metrics["apriori"] = {"transactions_chansons": int(len(trans)),
                          "items": int(trans.shape[1]),
                          "regles_hit": int(len(r_hit)), "regles_humeur": int(len(r_mood)),
                          "artistes_multi_genres": int(len(g_trans)),
                          "regles_genres": int(len(r_genre))}
    print(json.dumps(metrics["apriori"], indent=2, ensure_ascii=False))
    cols = ["antecedents", "consequents", "support", "confidence", "lift"]
    print("\nTop règles → HIT :\n", r_hit.head(8)[cols].to_string(index=False) if not r_hit.empty else "(aucune)")
    print("\nTop règles genres :\n", r_genre.head(8)[cols].to_string(index=False) if not r_genre.empty else "(aucune)")

    if not r_genre.empty:
        top = r_genre.head(40)
        G = nx.DiGraph()
        for _, r in top.iterrows():
            G.add_edge(r["antecedents"], r["consequents"], weight=r["lift"])
        plt.figure(figsize=(11, 8))
        pos = nx.spring_layout(G, k=0.9, seed=RANDOM_STATE)
        nx.draw_networkx_nodes(G, pos, node_color="#ffd8a8", node_size=900, edgecolors="#e8590c")
        nx.draw_networkx_labels(G, pos, font_size=8)
        w = [G[u][v]["weight"] for u, v in G.edges()]
        nx.draw_networkx_edges(G, pos, width=[0.5 + 2 * x / max(w) for x in w],
                               edge_color="#868e96", arrows=True, arrowsize=12)
        plt.title("ADN des genres : règles Apriori entre genres (épaisseur = lift)")
        plt.axis("off")
        savefig("06_reseau_genres.png")

    # ------------------------------------------------------------ Sauvegarde
    step("Sauvegarde des modèles pour l'application")
    keep = ["track_id", "track_name", "main_artist", "artists", "album_name", "track_genre",
            "all_genres", "popularity", "hit", "explicit", "mood_id", "mood",
            "danceability", "energy", "valence", "acousticness", "speechiness",
            "instrumentalness", "liveness", "loudness", "tempo", "duration_ms",
            "mode", "key", "time_signature"]
    joblib.dump({
        "df": df[keep], "scaler": scaler, "kmeans": kmeans, "mood_names": names,
        "pca": pca, "rf": rf, "importance": importance, "edges": edges,
        "hit_rules": r_hit, "mood_rules": r_mood, "genre_rules": r_genre,
        "genres": sorted(df["track_genre"].unique()), "metrics": metrics,
    }, MODELS_DIR / "artifacts.joblib", compress=3)
    with open(REPORTS_DIR / "metriques.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"  -> models/artifacts.joblib et reports/metriques.json")
    print(f"\nTerminé en {time.time() - t0:.0f} s. Lancez : streamlit run app/app.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="échantillon de 20 000 chansons")
    main(parser.parse_args().fast)
