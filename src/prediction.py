"""Algorithme 3 : Random Forest, prédire si une chanson sera un hit."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from .config import HIT_FEATURES, RANDOM_STATE

CAT_FEATURES = ["track_genre"]


def _pipeline(model) -> Pipeline:
    pre = ColumnTransformer([
        ("num", "passthrough", HIT_FEATURES),
        ("genre", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
    ])
    return Pipeline([("pre", pre), ("model", model)])


def split(df: pd.DataFrame):
    X = df[HIT_FEATURES + CAT_FEATURES]
    y = df["hit"]
    # stratify : garder la même proportion de hits dans l'entraînement et le test
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)


def _scores(name, model, X_test, y_test) -> dict:
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    return {
        "modele": name,
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision_hit": round(precision_score(y_test, pred, zero_division=0), 4),
        "rappel_hit": round(recall_score(y_test, pred), 4),
        "f1_hit": round(f1_score(y_test, pred), 4),
        "roc_auc": round(roc_auc_score(y_test, proba), 4) if y_test.nunique() > 1 else None,
    }


def train_and_evaluate(df: pd.DataFrame):
    """Entraîne le Random Forest et le compare à deux références :
    - un modèle "naïf" qui prédit toujours la classe majoritaire
    - un arbre de décision simple
    """
    X_train, X_test, y_train, y_test = split(df)

    # Les hits sont rares (classes déséquilibrées) : class_weight rééquilibre
    rf = _pipeline(RandomForestClassifier(
        n_estimators=150, max_depth=25, min_samples_leaf=10,
        class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE))
    tree = _pipeline(DecisionTreeClassifier(
        max_depth=8, min_samples_leaf=50, class_weight="balanced", random_state=RANDOM_STATE))
    dummy = _pipeline(DummyClassifier(strategy="most_frequent"))

    results = []
    for name, model in [("Référence naïve", dummy), ("Arbre de décision", tree),
                        ("Random Forest", rf)]:
        model.fit(X_train, y_train)
        results.append(_scores(name, model, X_test, y_test))

    cm = confusion_matrix(y_test, rf.predict(X_test))
    return rf, pd.DataFrame(results), cm


def feature_importance(rf: Pipeline) -> pd.Series:
    """Importance des variables ; les colonnes de genre sont regroupées en 'genre'."""
    names = rf.named_steps["pre"].get_feature_names_out()
    imp = pd.Series(rf.named_steps["model"].feature_importances_, index=names)
    grouped = imp.groupby(lambda n: "genre" if n.startswith("genre__") else n.split("__", 1)[1])
    return grouped.sum().sort_values(ascending=False)


def predict_hit(rf: Pipeline, song: dict) -> float:
    """Probabilité (0-1) qu'une chanson décrite par ses caractéristiques soit un hit."""
    return float(rf.predict_proba(pd.DataFrame([song]))[0, 1])
