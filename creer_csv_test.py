
"""Création d'un fichier CSV pour tester la prédiction en lot."""

import pandas as pd

from simulateurs import ChemineeNOx
from pretraitement import nettoyer_donnees

# Générer les données du procédé
procede = ChemineeNOx()

donnees = procede.generer(
    n=4300,
    graine=0,
    anomalies=True
)

# Nettoyer les variables d'entrée
X_propre = nettoyer_donnees(donnees.X)

# Sélectionner cinq lignes complètes
X_test = X_propre.dropna().head(5)

# Sauvegarder le CSV
X_test.to_csv(
    "test_nox.csv",
    index=False,
    sep=";"
)

print("Fichier test_nox.csv créé.")
print("Dimensions :", X_test.shape)
print(X_test)
