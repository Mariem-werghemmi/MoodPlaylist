"""MoodPlaylist : application Streamlit.  Lancement : streamlit run app/app.py"""
import sys
from pathlib import Path

import joblib
import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import association, prediction, recommandation  # noqa: E402
from src.clustering import MOOD_EMOJIS  # noqa: E402
from src.config import HIT_THRESHOLD, MOOD_FEATURES  # noqa: E402

st.set_page_config(page_title="MoodPlaylist", page_icon="🎵", layout="wide")
MOOD_COLORS = {"Fête": "#e8590c", "Intense": "#c92a2a", "Calme": "#2b8a3e",
               "Mélancolie": "#364fc7", "Sombre": "#495057"}


@st.cache_resource(show_spinner="Chargement des modèles…")
def load():
    path = ROOT / "models" / "artifacts.joblib"
    art = None
    if path.exists():
        try:
            art = joblib.load(path)
        except Exception:
            art = None  # modèles créés avec d'autres versions de Python / scikit-learn
    if art is None:
        if not (ROOT / "data" / "dataset.csv").exists():
            st.error("Dataset introuvable : placez dataset.csv dans le dossier data/.")
            st.stop()
        import train  # noqa: E402
        with st.spinner("Entraînement des modèles sur cet ordinateur (environ 1 minute)…"):
            train.main(fast=False)
        art = joblib.load(path)
    X = art["scaler"].transform(art["df"][MOOD_FEATURES])
    art["X"] = X
    art["knn"] = recommandation.fit_knn(X)
    return art


A = load()
df, X = A["df"], A["X"]


def label(m):
    return f"{MOOD_EMOJIS.get(m, '🎵')} {m}"


def track_table(t: pd.DataFrame, extra=()):
    t = t.copy()
    t["écouter"] = "https://open.spotify.com/track/" + t["track_id"]
    cols = ["track_name", "main_artist", "track_genre", "mood", "popularity", *extra, "écouter"]
    st.dataframe(
        t[cols].rename(columns={"track_name": "Titre", "main_artist": "Artiste",
                                "track_genre": "Genre", "mood": "Humeur",
                                "popularity": "Popularité"}),
        hide_index=True, width="stretch",
        column_config={"écouter": st.column_config.LinkColumn("Spotify", display_text="▶ écouter"),
                       "Popularité": st.column_config.ProgressColumn(min_value=0, max_value=100,
                                                                     format="%d")})


def radar(rows: dict):
    """rows = {nom: série de valeurs MOOD_FEATURES}; tempo ramené entre 0 et 1."""
    fig = go.Figure()
    cats = ["valence", "energy", "danceability", "acousticness", "tempo"]
    for name, s in rows.items():
        vals = [float(s[c]) if c != "tempo" else float(s[c]) / 200 for c in cats]
        fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=cats + cats[:1], fill="toself",
                                      name=name, line_color=MOOD_COLORS.get(name)))
    fig.update_layout(polar=dict(radialaxis=dict(range=[0, 1])), height=380,
                      margin=dict(l=70, r=70, t=40, b=40))
    return fig


# ------------------------------------------------------------------ navigation
st.sidebar.title("🎵 MoodPlaylist")
page = st.sidebar.radio("Navigation", ["🏠 Accueil", "🎭 Mon humeur", "🔍 Chansons similaires",
                                       "⭐ Hit ou pas ?", "🧬 ADN des genres"])
st.sidebar.markdown("---")
st.sidebar.caption("Mini-projet Data Mining — 3 DNI 2026\n\n"
                   "K-Means · KNN · Random Forest · Apriori")

# ------------------------------------------------------------------ accueil
if page == "🏠 Accueil":
    st.title("🎵 MoodPlaylist")
    st.subheader("La musique selon ton humeur, grâce au Data Mining")
    m = A["metrics"]
    c = st.columns(4)
    c[0].metric("Chansons analysées", f"{m['donnees']['nb_chansons']:,}".replace(",", " "))
    c[1].metric("Genres", m["donnees"]["nb_genres"])
    c[2].metric("Humeurs découvertes", m["kmeans"]["k"])
    c[3].metric("Règles d'association", m["apriori"]["regles_hit"] + m["apriori"]["regles_genres"])

    st.markdown("### Les 4 algorithmes du projet")
    cols = st.columns(4)
    algos = [
        ("1 · K-Means", "Clustering", "Regroupe les chansons en **humeurs** à partir de la "
         "valence, l'énergie, la dansabilité, l'acoustique et le tempo."),
        ("2 · KNN", "Similarité", "Trouve les **k chansons les plus proches** d'un titre "
         "(distance cosinus) pour recommander."),
        ("3 · Random Forest", "Classification", f"Prédit si une chanson sera un **hit** "
         f"(popularité ≥ {HIT_THRESHOLD})."),
        ("4 · Apriori", "Règles d'association", "Explique **pourquoi** une chanson devient un hit "
         "et découvre les **fusions de genres**."),
    ]
    for col, (t, fam, txt) in zip(cols, algos):
        with col.container(border=True):
            st.markdown(f"**{t}**")
            st.caption(fam)
            st.markdown(txt)

    st.markdown("### Les humeurs découvertes par K-Means")
    prof = df.groupby("mood")[MOOD_FEATURES].mean()
    st.plotly_chart(radar({m: prof.loc[m] for m in prof.index}))

# ------------------------------------------------------------------ humeur
elif page == "🎭 Mon humeur":
    st.title("🎭 Quelle est ton humeur ?")
    names = A["mood_names"]
    mood_id = st.radio("Choisis une humeur", list(names), horizontal=True,
                       format_func=lambda i: label(names[i]))
    mood = names[mood_id]
    c1, c2 = st.columns([3, 2])
    with c1:
        n = st.slider("Nombre de titres", 10, 50, 20)
        if "seed" not in st.session_state:
            st.session_state.seed = 0
        if st.button("🔀 Nouvelle playlist"):
            st.session_state.seed += 1
        pl = recommandation.mood_playlist(df, X, A["kmeans"], mood_id, n=n,
                                          seed=st.session_state.seed)
        st.markdown(f"#### Playlist {label(mood)} — {len(pl)} titres")
        track_table(pl)
    with c2:
        sub = df[df["mood"] == mood]
        st.metric("Chansons dans cette humeur", f"{len(sub):,}".replace(",", " "))
        st.metric("Taux de hits", f"{100 * sub['hit'].mean():.1f} %")
        st.plotly_chart(radar({mood: sub[MOOD_FEATURES].mean()}))

    st.markdown("#### Carte des humeurs (projection ACP de 5 000 chansons)")
    idx = np.random.default_rng(0).choice(len(df), min(5000, len(df)), replace=False)
    P = A["pca"].transform(X[idx])
    pdf = df.iloc[idx][["track_name", "main_artist", "mood"]].assign(x=P[:, 0], y=P[:, 1])
    fig = px.scatter(pdf, x="x", y="y", color="mood", hover_data=["track_name", "main_artist"],
                     color_discrete_map=MOOD_COLORS, opacity=0.6,
                     labels={"x": "Composante 1", "y": "Composante 2", "mood": "Humeur"})
    fig.update_traces(marker_size=4)
    st.plotly_chart(fig)
    rules = A["mood_rules"]
    if not rules.empty:
        r = rules[rules["consequents"] == f"humeur={mood}"].head(5)
        if not r.empty:
            st.markdown(f"#### Ce qui caractérise l'humeur {mood} (règles Apriori)")
            st.dataframe(r[["antecedents", "consequents", "support", "confidence", "lift"]],
                         hide_index=True, width="stretch")

# ------------------------------------------------------------------ similaires
elif page == "🔍 Chansons similaires":
    st.title("🔍 Trouver des chansons similaires (KNN)")
    q = st.text_input("Tape un titre ou un artiste", placeholder="ex. Blinding Lights, Adele…")
    if q:
        mask = (df["track_name"].str.contains(q, case=False, regex=False)
                | df["artists"].str.contains(q, case=False, regex=False))
        matches = df[mask].sort_values("popularity", ascending=False).head(50)
    else:
        matches = df.nlargest(50, "popularity")
    if matches.empty:
        st.warning("Aucune chanson trouvée.")
        st.stop()
    choice = st.selectbox("Chanson de départ", matches.index,
                          format_func=lambda i: f"{df.loc[i, 'track_name']} — {df.loc[i, 'main_artist']}"
                                                f" ({df.loc[i, 'track_genre']})")
    c1, c2 = st.columns(2)
    k = c1.slider("Nombre de voisins k", 5, 30, 10)
    same = c2.toggle("Rester dans la même humeur", value=True)
    res = recommandation.similar_tracks(df, X, A["knn"], int(choice), n=k, same_mood=same)
    st.info(f"Humeur de la chanson de départ : **{label(df.loc[choice, 'mood'])}**")
    track_table(res, extra=("similarite_%",))
    if not res.empty:
        st.plotly_chart(radar({"Chanson choisie": df.loc[choice, MOOD_FEATURES],
                               "Moyenne des voisins": res[MOOD_FEATURES].mean()}))
    m = A["metrics"]["knn"]
    st.caption(f"Évaluation : {m['knn_meme_genre_%']} % des voisins KNN partagent un genre avec la "
               f"chanson de départ, contre {m['hasard_meme_genre_%']} % pour des chansons au hasard.")

# ------------------------------------------------------------------ hit
elif page == "⭐ Hit ou pas ?":
    st.title("⭐ Ta chanson sera-t-elle un hit ?")
    st.caption("Règle les caractéristiques d'une chanson : le Random Forest prédit, Apriori explique.")
    med = df.median(numeric_only=True)
    c1, c2, c3 = st.columns(3)
    song = {
        "danceability": c1.slider("Dansabilité", 0.0, 1.0, float(med["danceability"])),
        "energy": c1.slider("Énergie", 0.0, 1.0, float(med["energy"])),
        "valence": c1.slider("Joie (valence)", 0.0, 1.0, float(med["valence"])),
        "acousticness": c2.slider("Acoustique", 0.0, 1.0, float(med["acousticness"])),
        "speechiness": c2.slider("Paroles parlées (speechiness)", 0.0, 1.0, float(med["speechiness"])),
        "instrumentalness": c2.slider("Instrumental", 0.0, 1.0, 0.0),
        "tempo": c3.slider("Tempo (BPM)", 50.0, 210.0, float(med["tempo"])),
        "loudness": c3.slider("Volume (dB)", -30.0, 0.0, float(med["loudness"])),
        "duration_ms": c3.slider("Durée (secondes)", 60, 420, 200) * 1000,
    }
    c4, c5 = st.columns(2)
    genres = A["genres"]
    song["track_genre"] = c4.selectbox("Genre", genres, index=genres.index("pop") if "pop" in genres else 0)
    song["explicit"] = int(c5.toggle("Paroles explicites", value=False))
    song.update({"liveness": float(med["liveness"]), "mode": 1, "key": 5, "time_signature": 4})

    proba = prediction.predict_hit(A["rf"], song)
    mood_id = int(A["kmeans"].predict(A["scaler"].transform(pd.DataFrame([song])[MOOD_FEATURES]))[0])
    mood = A["mood_names"][mood_id]
    song["mood"] = mood

    r1, r2 = st.columns([1, 2])
    with r1:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=100 * proba, number={"suffix": " %"},
            title={"text": "Probabilité de hit"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#e8590c"},
                   "steps": [{"range": [0, 50], "color": "#f1f3f5"},
                             {"range": [50, 100], "color": "#ffe8cc"}]}))
        gauge.update_layout(height=260, margin=dict(l=20, r=20, t=50, b=10))
        st.plotly_chart(gauge)
        st.markdown(f"**Verdict :** {'🔥 HIT probable' if proba >= 0.5 else '🙂 pas un hit pour l’instant'}")
        st.markdown(f"**Humeur (K-Means) :** {label(mood)}")
    with r2:
        st.markdown("#### Pourquoi ? Les règles Apriori vérifiées par ta chanson")
        items = association.song_items(song, A["edges"])
        st.caption("Panier de ta chanson : " + " · ".join(sorted(items)))
        ex = association.explain_song(items, A["hit_rules"])
        if ex.empty:
            st.write("Aucune règle « → HIT » ne s'applique. Les règles les plus fortes sont :")
            ex = A["hit_rules"].head(3)
        st.dataframe(ex[["antecedents", "consequents", "support", "confidence", "lift"]],
                     hide_index=True, width="stretch")
        base = df["hit"].mean()
        st.caption(f"Lecture : sur l'ensemble des chansons, {100 * base:.1f} % sont des hits. "
                   "Un lift de 3 signifie que la condition rend un hit 3 fois plus probable.")

    with st.expander("📊 Performance du modèle et importance des variables"):
        st.dataframe(pd.DataFrame(A["metrics"]["prediction"]), hide_index=True,
                     width="stretch")
        imp = A["importance"].sort_values()
        st.plotly_chart(px.bar(imp, orientation="h", labels={"value": "importance", "index": ""}))

# ------------------------------------------------------------------ genres
elif page == "🧬 ADN des genres":
    st.title("🧬 L'ADN des genres musicaux (Apriori)")
    st.caption("Chaque artiste est un « panier » de genres. Apriori découvre quels genres vont ensemble.")
    rules = A["genre_rules"]
    if rules.empty:
        st.warning("Aucune règle trouvée.")
        st.stop()
    all_g = sorted(set(rules["antecedents"]) | set(rules["consequents"]))
    focus = st.selectbox("Filtrer sur un genre (optionnel)", ["(tous)"] + all_g)
    r = rules if focus == "(tous)" else rules[(rules["antecedents"] == focus) | (rules["consequents"] == focus)]
    top_n = st.slider("Nombre de règles affichées", 10, 100, 40)
    r = r.head(top_n)

    G = nx.DiGraph()
    for _, row in r.iterrows():
        G.add_edge(row["antecedents"], row["consequents"], lift=row["lift"])
    pos = nx.spring_layout(G, k=0.8, seed=1)
    ex, ey = [], []
    for u, v in G.edges():
        ex += [pos[u][0], pos[v][0], None]
        ey += [pos[u][1], pos[v][1], None]
    fig = go.Figure([
        go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="#adb5bd", width=1), hoverinfo="none"),
        go.Scatter(x=[pos[n][0] for n in G], y=[pos[n][1] for n in G], mode="markers+text",
                   text=list(G), textposition="top center",
                   marker=dict(size=[10 + 4 * G.degree(n) for n in G], color="#e8590c")),
    ])
    fig.update_layout(showlegend=False, height=550, xaxis_visible=False, yaxis_visible=False,
                      margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig)
    st.dataframe(r[["antecedents", "consequents", "support", "confidence", "lift"]]
                 .rename(columns={"antecedents": "Si l'artiste joue…", "consequents": "…il joue aussi"}),
                 hide_index=True, width="stretch")
