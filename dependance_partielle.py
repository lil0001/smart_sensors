
"""Courbes de dépendance partielle du Soft Sensor NOx."""

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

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
# 4. CHARGEMENT DU MODELE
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

X_validation = X_validation[colonnes]

print("Modèle chargé :", artefact.get("nom", "MLP"))


# --------------------------------------------------
# 5. VARIABLES A ETUDIER
# --------------------------------------------------

variables = ["FG3", "FO3", "FG8"]

for variable in variables:
    if variable not in colonnes:
        raise ValueError(
            f"La variable {variable} est absente du modèle."
        )


# --------------------------------------------------
# 6. CALCUL DES COURBES PDP
# --------------------------------------------------

print("\n===== CALCUL DES DEPENDANCES PARTIELLES =====")

dossier = Path("resultats")
dossier.mkdir(exist_ok=True)

resultats = []

fig, axes = plt.subplots(
    1,
    3,
    figsize=(17, 5)
)

for ax, variable in zip(axes, variables):

    print("Analyse de :", variable)

    valeurs = np.linspace(
        X_validation[variable].quantile(0.05),
        X_validation[variable].quantile(0.95),
        30
    )

    predictions_moyennes = []

    for valeur in valeurs:

        X_modifie = X_validation.copy()

        X_modifie[variable] = valeur

        predictions = modele.predict(X_modifie)

        moyenne = float(np.mean(predictions))

        predictions_moyennes.append(moyenne)

        resultats.append({
            "Variable": variable,
            "Valeur": valeur,
            "NOx_moyen_predit": moyenne
        })

    ax.plot(
        valeurs,
        predictions_moyennes,
        marker="o"
    )

    ax.set_title(f"Dépendance partielle : {variable}")
    ax.set_xlabel(variable)
    ax.set_ylabel("NOx moyen prédit")
    ax.grid(True, alpha=0.3)


# --------------------------------------------------
# 7. SAUVEGARDE
# --------------------------------------------------

plt.suptitle(
    "Courbes de dépendance partielle - Soft Sensor NOx"
)

plt.tight_layout()

plt.savefig(
    dossier / "08_dependance_partielle.png",
    dpi=300
)

df_resultats = pd.DataFrame(resultats)

df_resultats.to_csv(
    dossier / "dependance_partielle.csv",
    sep=";",
    index=False
)

plt.show()

print("\nAnalyse terminée.")
print("Fichiers enregistrés :")
print("- resultats/08_dependance_partielle.png")
print("- resultats/dependance_partielle.csv")
