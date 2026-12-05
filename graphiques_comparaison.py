
"""Graphiques comparatifs des six modèles NOx."""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Charger les résultats de validation
fichier = Path("resultats/comparaison_validation.csv")

df = pd.read_csv(fichier, sep=";")

# Créer le dossier des graphiques
dossier = Path("resultats")
dossier.mkdir(exist_ok=True)


def creer_graphique(colonne, titre, nom_fichier, ylabel):

    classement = df.sort_values(
        colonne,
        ascending=(colonne != "R")
    )

    plt.figure(figsize=(10, 6))

    plt.bar(
        classement["Modele"],
        classement[colonne]
    )

    plt.title(titre)
    plt.xlabel("Modèles")
    plt.ylabel(ylabel)

    plt.xticks(rotation=25, ha="right")
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        dossier / nom_fichier,
        dpi=300
    )

    plt.close()

    print("Graphique créé :", nom_fichier)


# Graphique RMSE
creer_graphique(
    "RMSE",
    "Comparaison des modèles - RMSE",
    "04_comparaison_rmse.png",
    "RMSE"
)

# Graphique MAE
creer_graphique(
    "MAE",
    "Comparaison des modèles - MAE",
    "05_comparaison_mae.png",
    "MAE"
)

# Graphique R
creer_graphique(
    "R",
    "Comparaison des modèles - Coefficient R",
    "06_comparaison_r.png",
    "Coefficient R"
)

print("\nTous les graphiques ont été créés.")
