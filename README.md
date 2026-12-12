# 🎵 MoodPlaylist : la musique selon ton humeur

> Mini-projet **Data Mining** — 3 DNI — 2026
> Recommandation musicale par humeur, prédiction de hits et découverte des fusions de genres
> avec **4 algorithmes** : K-Means, KNN, Random Forest et Apriori.

**Membres du groupe :** Mariem Werghemmi · Maissa Guezzi · Jihen Kammoun — Classe : 3 DNI

---

## 📌 Description

Comment choisir la bonne musique selon son humeur ? Qu'est-ce qui fait qu'une chanson devient un hit ?
MoodPlaylist analyse **plus de 100 000 titres Spotify** décrits par leurs caractéristiques audio
(énergie, joie, dansabilité, acoustique, tempo…) pour répondre à ces questions.

| Question | Algorithme | Famille |
|---|---|---|
| Quelles **humeurs** existent dans la musique ? | **K-Means** | Clustering (non supervisé) |
| Quelles chansons **ressemblent** à celle-ci ? | **KNN** | Plus proches voisins |
| Cette chanson va-t-elle être un **hit** ? | **Random Forest** | Classification (supervisée) |
| **Pourquoi** une chanson devient un hit ? Quels **genres** vont ensemble ? | **Apriori** | Règles d'association |

Les algorithmes sont reliés entre eux : les humeurs trouvées par K-Means servent à filtrer les
recommandations du KNN et deviennent des items pour Apriori, et les règles d'Apriori expliquent les
prédictions du Random Forest.

## 🖼️ Démo

| Mon humeur (K-Means) | Hit ou pas ? (Random Forest + Apriori) |
|---|---|
| ![humeur](screenshots/humeur.png) | ![hit](screenshots/hit.png) |

| Chansons similaires (KNN) | ADN des genres (Apriori) |
|---|---|
| ![similaires](screenshots/similaires.png) | ![genres](screenshots/genres.png) |

## 🗂️ Données

**Spotify Tracks Dataset** (Kaggle) : environ 114 000 titres répartis sur 114 genres.
→ Voir [`data/README.md`](data/README.md) pour le téléchargement.

**Préparation :**
- suppression des valeurs manquantes et aberrantes (tempo = 0) ;
- suppression des doublons (une chanson apparaît dans plusieurs genres, et il existe plusieurs versions d'un même titre) ;
- cible **HIT = popularité ≥ 70** ;
- standardisation des variables pour K-Means et KNN, et discrétisation en terciles pour Apriori.

## ⚙️ Installation

Prérequis : **Python 3.10+**

```bash
git clone https://github.com/Mariem-werghemmi/MoodPlaylist.git
cd MoodPlaylist
python -m venv venv
venv\Scripts\activate          # Windows   |   source venv/bin/activate   (Linux/Mac)
pip install -r requirements.txt
```

Placer ensuite `dataset.csv` dans le dossier `data/`.

## ▶️ Utilisation

**1. Lancer le pipeline Data Mining** (entraîne les modèles, génère les résultats et les figures) :
```bash
python train.py          # dataset complet (quelques minutes)
python train.py --fast   # échantillon de 20 000 chansons, pour tester
```

**2. Lancer l'application web :**
```bash
streamlit run app/app.py
```
puis ouvrir http://localhost:8501

| Page | Fonction |
|---|---|
| 🏠 Accueil | chiffres clés et profils des humeurs |
| 🎭 Mon humeur | playlist générée pour une humeur, avec la carte des humeurs |
| 🔍 Chansons similaires | recherche d'un titre, puis recommandations KNN |
| ⭐ Hit ou pas ? | réglage des caractéristiques, probabilité de hit et règles explicatives |
| 🧬 ADN des genres | réseau interactif des associations entre genres |

## 🔬 Méthodologie

### 1. K-Means : humeurs
- Variables : `valence`, `energy`, `danceability`, `acousticness`, `tempo` (standardisées).
- Choix de K par la **méthode du coude** et le **score de silhouette** (K = 2 à 10), puis **K = 5**.
- Chaque cluster est nommé d'après son centroïde : *Fête, Intense, Calme, Mélancolie, Sombre*.

![choix K](reports/figures/01_kmeans_choix_k.png)
![carte](reports/figures/02_carte_humeurs_acp.png)

### 2. KNN : recommandation
- Distance **cosinus** sur les variables standardisées, avec les voisins filtrés dans la même humeur.
- Évaluation : part des voisins qui partagent un genre avec la chanson de départ, **comparée au hasard**.

### 3. Random Forest : prédiction de hit
- 150 arbres, `class_weight="balanced_subsample"` (classes déséquilibrées), découpage 80/20 stratifié.
- Comparaison avec une référence naïve et un arbre de décision.
- Métriques : **F1 de la classe HIT** et **ROC AUC** (l'accuracy seule est trompeuse ici).

![importance](reports/figures/05_importance_variables.png)

### 4. Apriori : règles d'association
- **Recette d'un hit** : chaque chanson devient un panier d'items (`energy=haut`, `explicit=oui`,
  `humeur=Fête`, `HIT`…), et on cherche les règles `{…} → {HIT}`.
- **ADN des genres** : chaque artiste devient un panier de genres, et on cherche les règles `{genre A} → {genre B}`.
- Indicateurs : support, confiance, **lift** (lift > 1 = association réelle). Les règles redondantes sont élaguées.

![genres](reports/figures/06_reseau_genres.png)

## 📊 Résultats

> Résultats obtenus sur le dataset complet avec `python train.py` (détails dans `reports/`).

**Données :** 114 000 lignes brutes → **81 198 chansons uniques**, 17 635 artistes et 113 genres.
Seulement **3,7 %** des chansons sont des hits (popularité ≥ 70) : les classes sont très déséquilibrées.

| Algorithme | Indicateur | Résultat |
|---|---|---|
| K-Means | silhouette (K = 5) | 0,219 |
| KNN | voisins partageant un genre avec la chanson de départ | **9,8 %** contre 1,3 % au hasard (**× 7,3**) |
| Random Forest | ROC AUC / rappel HIT / F1 HIT | **0,865** / 0,648 / 0,265 |
| Apriori | règles → HIT / règles d'humeur / règles entre genres | 36 / 47 / 110 |

### Les 5 humeurs découvertes

| Humeur | Profil moyen | Chansons | Taux de hits |
|---|---|---|---|
| 🎉 Fête | joyeuse (valence 0,73), énergique (0,74), dansante (0,71) | 22 728 | **5,4 %** |
| 🖤 Sombre | énergique (0,76) mais peu joyeuse (0,27), très peu acoustique | 18 421 | 3,8 % |
| 😌 Calme | acoustique (0,69), énergie modérée (0,45) | 15 504 | 3,0 % |
| 🔥 Intense | très rapide (163 BPM), énergique (0,81) | 14 192 | 3,3 % |
| 🌧️ Mélancolie | triste (0,19), peu d'énergie (0,22), très acoustique (0,83) | 10 353 | 1,5 % |

> Le score de silhouette baisse quand K augmente (de 0,30 pour K = 2 à 0,20 pour K = 10) : les humeurs
> musicales forment un continuum plutôt que des groupes très séparés. K = 5 a été retenu comme compromis
> entre qualité et interprétabilité.

### Prédiction de hit

| Modèle | Accuracy | Précision HIT | Rappel HIT | F1 HIT | ROC AUC |
|---|---|---|---|---|---|
| Référence naïve | 0,963 | 0 | 0 | 0 | 0,500 |
| Arbre de décision | 0,595 | 0,067 | 0,771 | 0,124 | 0,745 |
| **Random Forest** | 0,866 | **0,166** | 0,648 | **0,265** | **0,865** |

- La référence naïve a la **meilleure accuracy (96 %) mais ne trouve aucun hit** : l'accuracy est trompeuse ici.
- Le Random Forest retrouve **65 % des hits**, avec une AUC de 0,87.
- La variable la plus importante est **le genre (41 %)**, devant l'instrumentalité (12 %) : la popularité
  dépend plus du style musical que du son lui-même.

### Règles d'association (Apriori)

**Recette d'un hit** (sur l'ensemble des chansons, 3,7 % sont des hits) :

| Si… | alors | confiance | lift |
|---|---|---|---|
| explicit = oui | HIT | 7,7 % | **2,07** |
| danceability = haute, energy = moyenne, acousticness = moyenne | HIT | 7,6 % | 2,04 |
| humeur = Fête, danceability = haute, energy = moyenne | HIT | 6,8 % | 1,84 |

→ Une chanson explicite a **2 fois plus de chances** d'être un hit. Les hits sont dansants mais d'énergie
**moyenne** : ni trop calmes, ni trop intenses.

**Caractérisation des humeurs :** `{energy = haute, tempo = haut} → humeur = Intense` (confiance 73 %, lift 4,2).

**ADN des genres** (7 976 artistes multi-genres) :

| Si l'artiste joue… | il joue aussi | confiance | lift |
|---|---|---|---|
| cantopop | mandopop | 95 % | 151 |
| forró | sertanejo | 71 % | 54 |
| rockabilly | rock-n-roll | 68 % | 47 |
| disney | show-tunes | 73 % | 38 |
| hardstyle | happy | 54 % | 30 |

→ Les règles retrouvent des **familles musicales réelles** (pop chinoise, musiques brésiliennes, rock des années 50,
comédies musicales), sans qu'on ait donné cette information à l'algorithme.

### Limites

- Prédire la popularité à partir du son reste difficile (précision de 17 %). Des facteurs absents des données
  comptent beaucoup : notoriété de l'artiste, marketing, réseaux sociaux.
- Les humeurs sont définies par l'audio seul, sans les paroles.
- Le seuil de hit (70) est un choix arbitraire.

## 📁 Structure du projet

```
MoodPlaylist/
├── train.py               # pipeline complet
├── src/
│   ├── config.py          # paramètres
│   ├── preparation.py     # nettoyage
│   ├── clustering.py      # K-Means
│   ├── recommandation.py  # KNN
│   ├── prediction.py      # Random Forest
│   └── association.py     # Apriori
├── app/app.py             # application Streamlit
├── reports/               # résultats (CSV, JSON, figures)
├── models/                # modèles générés (non versionnés)
├── data/                  # dataset (non versionné)
└── screenshots/           # captures de l'application
```

## 🧰 Technologies

Python · pandas · scikit-learn · mlxtend · Streamlit · Plotly · Matplotlib · NetworkX

## 🚀 Pistes d'amélioration

- Ajouter l'analyse des paroles (sentiment) pour affiner les humeurs.
- Connecter l'API Spotify pour analyser n'importe quel titre en direct.
- Comparer K-Means à DBSCAN, et Apriori à FP-Growth.
