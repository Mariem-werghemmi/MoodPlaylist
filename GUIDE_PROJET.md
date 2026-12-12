# 📘 Guide du projet MoodPlaylist : toutes les étapes

> Document de travail pour le groupe. Il explique ce que le professeur demande,
> ce que fait chaque partie du projet et ce qu'il reste à faire avant le **12/12/2026 à 23h59**.

---

## 1. Ce que le professeur demande

| Exigence | Ce qu'on fait dans MoodPlaylist |
|---|---|
| Au moins **1 algorithme de Data Mining** vu en cours | **4 algorithmes** : K-Means, KNN, Random Forest, Apriori |
| Type de réalisation libre (application ou expérimentation) | **Les deux** : une expérimentation (`train.py` + `reports/`) et une application web (Streamlit) |
| Rendu sous forme de **dépôt GitHub** | Dossier `MoodPlaylist/` à pousser sur GitHub |
| **README clair** : installation, dépendances, commandes, utilisation, description, démo | `README.md` (ajouter les captures d'écran dans `screenshots/`) |
| **Email** avec noms, prénoms, classe, titre et lien GitHub | Modèle prêt dans la section 7 |
| Groupe de **3 maximum** | À compléter |
| Travail **original** | Sujet, pipeline et application conçus pour le projet (voir section 8) |

**Critères d'évaluation et comment on y répond :**
- **Créativité et intérêt du sujet** : recommandation par humeur, prédiction de hits, « ADN » des genres musicaux.
- **Organisation et clarté** : code découpé en modules (`src/`), un script unique pour tout lancer et un README structuré.
- **Pertinence du Data Mining** : chaque algorithme répond à une question différente et les résultats se complètent (K-Means fournit les humeurs utilisées par le KNN et par Apriori, et Apriori explique les prédictions du Random Forest).

---

## 2. Vue d'ensemble du pipeline

```
Dataset Spotify (Kaggle, ~114 000 lignes)
        │
        ▼
 ÉTAPE 1  Préparation : nettoyage, doublons, création de la cible HIT
        │
        ├──► ÉTAPE 2  K-Means       → 5 humeurs (Fête, Intense, Calme, Mélancolie, Sombre)
        ├──► ÉTAPE 3  KNN           → chansons similaires (dans la même humeur)
        ├──► ÉTAPE 4  Random Forest → hit ou pas ? (+ importance des variables)
        └──► ÉTAPE 5  Apriori       → (a) recette d'un hit  (b) ADN des genres
        │
        ▼
 ÉTAPE 6  Application Streamlit (5 pages)
 ÉTAPE 7  README + captures + GitHub + email
```

---

## 3. Les étapes en détail

### Étape 0 : récupérer les données
- Dataset : **Spotify Tracks Dataset** (Kaggle, auteur *maharshipandya*).
- Télécharger `dataset.csv` et le placer dans `data/dataset.csv`.
- Colonnes utiles : `track_name`, `artists`, `track_genre`, `popularity`, et les caractéristiques audio
  `danceability`, `energy`, `valence`, `acousticness`, `tempo`, `speechiness`, `loudness`…

**Signification des variables audio** (calculées par Spotify, entre 0 et 1 sauf indication) :

| Variable | Signification |
|---|---|
| `valence` | joie / positivité de la chanson |
| `energy` | intensité, puissance |
| `danceability` | facilité à danser dessus |
| `acousticness` | probabilité que la chanson soit acoustique |
| `speechiness` | part de paroles parlées (rap, podcast) |
| `tempo` | vitesse en BPM |
| `popularity` | popularité de 0 à 100 |

### Étape 1 : préparation des données (`src/preparation.py`)
1. Suppression des lignes incomplètes.
2. **Doublons** : une même chanson apparaît dans plusieurs genres. On garde **une ligne par `track_id`**
   et on conserve la liste de ses genres. On garde aussi une seule version par couple titre + artiste.
3. Suppression des valeurs aberrantes (tempo = 0).
4. Création de la cible : **HIT = 1 si popularité ≥ 70**, sinon 0.

> ⚠️ Les doublons ne sont **pas** supprimés pour Apriori (usage b), car c'est justement
> l'appartenance d'un artiste à plusieurs genres qu'on y analyse.

### Étape 2 : K-Means, découvrir les humeurs (`src/clustering.py`)
- **Famille** : clustering, non supervisé.
- **Principe** : regrouper les chansons en K groupes ; chaque chanson va au centre (centroïde) le plus proche.
- **Variables** : valence, energy, danceability, acousticness, tempo, **standardisées**
  (sinon le tempo, autour de 120, écraserait les autres variables qui sont entre 0 et 1).
- **Choix de K** : méthode du **coude** (inertie) et **score de silhouette** pour K de 2 à 10,
  voir `reports/figures/01_kmeans_choix_k.png`. On retient **K = 5**, bon compromis entre qualité et interprétabilité.
- **Nommage** : chaque cluster reçoit un nom d'humeur d'après son centroïde (ex. valence + énergie +
  danse élevées = « Fête »), avec une affectation optimale pour qu'aucun nom ne soit utilisé deux fois.
- **Résultats** : `reports/humeurs_profils.csv`, figures 02 (carte ACP) et 03 (profils).

### Étape 3 : KNN, recommander des chansons similaires (`src/recommandation.py`)
- **Famille** : méthode des plus proches voisins.
- **Principe** : pour une chanson donnée, chercher les k chansons dont le profil audio est le plus proche.
- **Distance** : **cosinus**, qui compare la « forme » du profil (l'équilibre entre énergie, joie, danse…).
- **Lien avec K-Means** : on filtre les voisins pour rester dans la même humeur.
- **Évaluation** : part des voisins qui partagent un genre avec la chanson de départ, **comparée au hasard**
  (`reports/metriques.json` → `knn`). Si le KNN fait nettement mieux que le hasard, la recommandation a du sens.

### Étape 4 : Random Forest, prédire un hit (`src/prediction.py`)
- **Famille** : classification supervisée (ensemble d'arbres de décision qui votent).
- **Variables** : caractéristiques audio, durée, contenu explicite et genre (encodé en one-hot).
- **Découpage** : 80 % entraînement / 20 % test, **stratifié** (même proportion de hits des deux côtés).
- **Classes déséquilibrées** : peu de chansons sont des hits, d'où `class_weight="balanced_subsample"`.
- **Comparaison** avec une **référence naïve** (qui prédit toujours « pas hit ») et un **arbre de décision**.
- **Métriques** : on regarde le **F1-score de la classe HIT** et l'**AUC**, pas seulement l'accuracy
  (la référence naïve obtient une très bonne accuracy alors qu'elle ne trouve aucun hit !).
- **Résultats** : `reports/prediction_resultats.csv`, figures 04 (matrice de confusion) et 05 (importance des variables).

> 💡 À dire à l'oral : prédire un hit à partir du son seul est **difficile**. La popularité dépend aussi
> du marketing, de la notoriété de l'artiste et des réseaux sociaux. Un F1 modeste n'est pas un échec :
> c'est un résultat d'analyse en soi.

### Étape 5 : Apriori, règles d'association (`src/association.py`)
- **Famille** : règles d'association (« panier de la ménagère »).
- **Problème** : Apriori travaille sur des **transactions** (des paniers d'items), pas sur des nombres.
- **Solution** : **discrétisation** de chaque variable en 3 niveaux (faible / moyen / haut, par terciles).

**Usage (a), la recette d'un hit.** Une chanson devient un panier :
`{danceability=haut, energy=haut, explicit=oui, humeur=Fête, HIT}`.
On cherche les règles `{conditions} → {HIT}`.

**Usage (b), l'ADN des genres.** Un artiste devient un panier de genres : `{hip-hop, r-n-b, pop}`.
On cherche les règles `{genre A} → {genre B}`.

**Les 3 indicateurs à savoir expliquer :**

| Indicateur | Définition | Exemple de lecture |
|---|---|---|
| **Support** | part des transactions contenant A et B | 0,02 = 2 % des chansons |
| **Confiance** | P(B \| A) : quand A est présent, B l'est aussi dans X % des cas | 0,35 = 35 % |
| **Lift** | confiance / fréquence de B. **Lift > 1 = vraie association** | lift 4 = 4 fois plus probable que la moyenne |

> Pour les hits, la confiance paraît faible (ex. 30 %), car les hits sont rares. C'est le **lift** qui montre
> que la règle est intéressante.

Les règles redondantes sont élaguées : une règle plus longue n'est gardée que si elle est plus fiable que ses versions plus courtes.
**Résultats** : `reports/regles_hit.csv`, `regles_humeur.csv`, `regles_genres.csv` et la figure 06 (réseau des genres).

### Étape 6 : application Streamlit (`app/app.py`)

| Page | Algorithme(s) | Ce qu'on montre |
|---|---|---|
| 🏠 Accueil | tous | chiffres clés, les 4 algorithmes, radar des humeurs |
| 🎭 Mon humeur | K-Means (+ Apriori) | playlist d'une humeur, carte ACP, règles qui décrivent l'humeur |
| 🔍 Chansons similaires | KNN | recherche d'un titre, puis ses k voisins avec un % de similarité |
| ⭐ Hit ou pas ? | Random Forest + Apriori + K-Means | curseurs, probabilité de hit, règles qui l'expliquent, humeur détectée |
| 🧬 ADN des genres | Apriori | graphe interactif des associations entre genres |

### Étape 7 : livrer
1. Lancer `python train.py` sur le **vrai** dataset.
2. Lancer l'application et faire **4 ou 5 captures d'écran** (une par page) dans `screenshots/`.
3. Compléter le README (noms, captures, résultats chiffrés de `reports/metriques.json`).
4. Pousser sur GitHub (section 6), puis envoyer l'email (section 7).

---

## 4. Contenu du dépôt GitHub

```
MoodPlaylist/
├── README.md              ← page d'accueil du dépôt (obligatoire)
├── GUIDE_PROJET.md        ← ce guide
├── requirements.txt       ← dépendances Python
├── .gitignore             ← exclut le CSV et les modèles (trop lourds)
├── train.py               ← lance tout le pipeline Data Mining
├── src/
│   ├── config.py          ← paramètres (variables, seuil de hit, K…)
│   ├── preparation.py     ← étape 1
│   ├── clustering.py      ← étape 2 : K-Means
│   ├── recommandation.py  ← étape 3 : KNN
│   ├── prediction.py      ← étape 4 : Random Forest
│   └── association.py     ← étape 5 : Apriori
├── app/app.py             ← étape 6 : application Streamlit
├── data/README.md         ← où télécharger le dataset
├── reports/               ← résultats générés (CSV, JSON, figures) → À POUSSER
├── models/                ← modèles générés → NON poussés (trop lourds)
└── screenshots/           ← captures de l'application pour le README
```

> Pousser le dossier `reports/` : le professeur voit ainsi les résultats sans avoir à relancer le code.

---

## 5. Mode d'emploi (à tester avant de rendre)

```bash
python -m venv venv
venv\Scripts\activate            # Windows  (Linux/Mac : source venv/bin/activate)
pip install -r requirements.txt
# placer dataset.csv dans data/
python train.py                  # 2 à 5 min sur le dataset complet
streamlit run app/app.py         # ouvre http://localhost:8501
```
Pour un test rapide : `python train.py --fast` (échantillon de 20 000 lignes).

---

## 6. Publier sur GitHub

```bash
cd MoodPlaylist
git init
git add .
git commit -m "MoodPlaylist : mini-projet Data Mining"
git branch -M main
git remote add origin https://github.com/<votre-compte>/MoodPlaylist.git
git push -u origin main
```
Vérifier ensuite sur github.com que le README s'affiche avec les images et que le dépôt est **public**.

---

## 7. Modèle d'email

> **À :** yassine-net@hotmail.fr
> **Objet :** Mini-projet Data Mining 3 DNI : MoodPlaylist
>
> Bonjour Monsieur,
>
> Veuillez trouver ci-dessous les informations de notre mini-projet de Data Mining.
>
> - **Groupe :** NOM Prénom, NOM Prénom, NOM Prénom
> - **Classe :** 3 DNI
> - **Titre du sujet :** MoodPlaylist : recommandation musicale par humeur et prédiction de hits
>   (K-Means, KNN, Random Forest, Apriori)
> - **Lien GitHub :** https://github.com/<votre-compte>/MoodPlaylist
>
> Cordialement,
> Mariem Werghemmi

À envoyer **au plus tard le 12/12/2026 à 23h59**, idéalement la veille.

---

## 8. Préparer les questions du professeur

| Question probable | Réponse |
|---|---|
| Pourquoi K = 5 ? | Coude et silhouette (figure 01), et 5 humeurs restent interprétables |
| Pourquoi standardiser ? | K-Means et KNN utilisent des distances ; sans standardisation, le tempo domine |
| Pourquoi la distance cosinus ? | Elle compare l'équilibre du profil audio plutôt que son intensité absolue |
| Pourquoi ne pas regarder l'accuracy ? | Les classes sont déséquilibrées : la référence naïve a une bonne accuracy et 0 hit trouvé |
| Différence entre confiance et lift ? | Le lift corrige par la fréquence de la conséquence ; lift > 1 = association réelle |
| Comment Apriori traite des nombres ? | Par discrétisation en terciles (faible / moyen / haut) |
| Limites du projet ? | Popularité influencée par des facteurs externes, humeurs définies par l'audio seul, seuil de hit arbitraire |
| Pistes d'amélioration ? | Paroles (analyse de sentiment), API Spotify en direct, autres seuils de hit, DBSCAN pour comparer |

**Originalité :** il faut que **chaque membre** comprenne et sache expliquer le code. Personnalisez le projet :
testez d'autres valeurs (K, seuil de hit, min_support) et commentez vos résultats dans le README.

---

## 9. ✅ Checklist finale

- [ ] `python train.py` exécuté sur le vrai dataset
- [ ] Résultats vérifiés dans `reports/` (les noms d'humeurs correspondent-ils aux profils ?)
- [ ] Application testée sur les 5 pages
- [ ] Captures d'écran dans `screenshots/`
- [ ] README complété (noms, résultats, captures)
- [ ] Dépôt GitHub **public**, README visible
- [ ] Email envoyé avant le 12/12/2026 à 23h59
