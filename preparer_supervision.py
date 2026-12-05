
"""Préparation des limites de supervision du Soft Sensor NOx."""

import pandas as pd

from simulateurs import ChemineeNOx
from pretraitement import nettoyer_donnees
from validation import separer_donnees
from supervision import calculer_limites


print("===== GENERATION DES DONNEES =====")

donnees = ChemineeNOx().generer(
    n=4300,
    graine=0,
    anomalies=True
)

print("\n===== PRETRAITEMENT =====")

X = nettoyer_donnees(donnees.X)
y = nettoyer_donnees(donnees.y_mesure)

df = pd.concat([X, y], axis=1).dropna()

X = df[donnees.X.columns]
y = df[donnees.y_mesure.columns]

print("Lignes conservées :", len(X))

print("\n===== SEPARATION =====")

X_train, _, _, _, _, _ = separer_donnees(X, y)

print("Train :", len(X_train))

print("\n===== CALCUL DES LIMITES =====")

limites = calculer_limites(X_train)

dossier = "resultats"
import os
os.makedirs(dossier, exist_ok=True)

limites.to_csv(
    os.path.join(dossier, "limites_supervision.csv"),
    sep=";",
    index=True,
    index_label="Variable"
)

print(limites)

print("\nFichier enregistré : resultats/limites_supervision.csv")
