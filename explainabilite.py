
"""Analyse de l'importance des variables du Soft Sensor NOx."""

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.inspection import permutation_importance

from simulateurs import ChemineeNOx
from pretraitement import nettoyer_donnees
from validation import separer_donnees


# --------------------------------------------------
# 1. GENERATION DES DONNEES
# --------------------------------------------------

print("\n===== GENERATION DES DONNEES =====")

donnees = ChemineeNOx().generer(
    n=4300,
    graine=0,
    anomalies=True
)


# --------------------------------------------------
# 2. PRETRAITEMENT
# --------------------------------------------------

print("\n===== PRETRAITEMENT =====")

X_nettoye = nettoyer_donnees(donnees.X)
y_nettoye = nettoyer_donnees(donnees.y_mesure)

df = pd.concat(
    [X_nettoye, y_nettoye],
    axis=1
).dropna()

X = df[donnees.X.columns]
y = df[donnees.y_mesure.columns[0]]

print("Nombre de lignes conservées :", len(df))


# --------------------------------------------------
# 3. SEPARATION DES DONNEES
# --------------------------------------------------

print("\n===== SEPARATION DES DONNEES =====")

(
    X_train,
    y_train,
    X_validation,
    y_validation,
    X_controle,
    y_controle
) = separer_donnees(X, y)

print("Train :", len(X_train))
print("Validation :", len(X_validation))
print("Contrôle :", len(X_controle))


# --------------------------------------------------
# 4. CHARGEMENT DU MEILLEUR MODELE
# --------------------------------------------------

print("\n===== CHARGEMENT DU MODELE =====")

fichier_modele = Path("modele_nox_selectionne.joblib")

if not fichier_modele.exists():
    raise FileNotFoundError(
        "Modèle sélectionné introuvable. "
        "Exécutez comparaison_avancee.py."
    )

artefact = joblib.load(fichier_modele)

modele = artefact["modele"]
colonnes = artefact["colonnes"]
nom_modele = artefact.get("nom", "MLP")

X_validation = X_validation[colonnes]

print("Modèle utilisé :", nom_modele)


# --------------------------------------------------
# 5. PERMUTATION IMPORTANCE
# --------------------------------------------------

print("\n===== IMPORTANCE DES VARIABLES =====")

resultat = permutation_importance(
    modele,
    X_validation,
    y_validation,
    scoring="neg_root_mean_squared_error",
    n_repeats=10,
    random_state=0,
    n_jobs=1
)

df_importance = pd.DataFrame({
    "Variable": colonnes,
    "Importance": resultat.importances_mean,
    "Ecart_type": resultat.importances_std
})

df_importance = df_importance.sort_values(
    by="Importance",
    ascending=False
)

print(df_importance.to_string(index=False))


# --------------------------------------------------
# 6. SAUVEGARDE DES RESULTATS
# --------------------------------------------------

dossier = Path("resultats")
dossier.mkdir(exist_ok=True)

df_importance.to_csv(
    dossier / "importance_variables.csv",
    sep=";",
    index=False
)


# --------------------------------------------------
# 7. GRAPHIQUE
# --------------------------------------------------

plt.figure(figsize=(10, 8))

plt.barh(
    df_importance["Variable"],
    df_importance["Importance"],
    xerr=df_importance["Ecart_type"]
)

plt.xlabel("Augmentation du RMSE après permutation")
plt.ylabel("Variables")
plt.title("Importance des variables - Soft Sensor NOx")
plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    dossier / "07_importance_variables.png",
    dpi=300
)

plt.show()

print("\nAnalyse terminée.")
print("Résultats enregistrés dans le dossier resultats.")
