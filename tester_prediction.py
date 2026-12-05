
"""Teste le modèle sauvegardé avec une vraie ligne NOx."""

import joblib
import pandas as pd

from simulateurs import ChemineeNOx
from pretraitement import nettoyer_donnees
from validation import separer_donnees


# 1. Générer les mêmes données que le projet
procede = ChemineeNOx()

donnees = procede.generer(
    n=4300,
    graine=0,
    anomalies=True
)

# 2. Nettoyer les données
X_propre = nettoyer_donnees(donnees.X)
y_propre = nettoyer_donnees(donnees.y_mesure)

alignees = pd.concat(
    [X_propre, y_propre],
    axis=1
).dropna()

X = alignees[donnees.X.columns]
y = alignees[donnees.y_mesure.columns]

# 3. Récupérer une ligne du jeu de contrôle
(
    X_train,
    y_train,
    X_validation,
    y_validation,
    X_controle,
    y_controle
) = separer_donnees(X, y)

ligne = X_controle.iloc[[0]]

# 4. Charger le modèle sauvegardé
donnees_modele = joblib.load("modele_nox.joblib")

modele = donnees_modele["modele"]
colonnes = donnees_modele["colonnes"]

# Vérifier l'ordre des variables
ligne = ligne[colonnes]

# 5. Calculer la prédiction
prediction = modele.predict(ligne)[0]

# 6. Afficher les 18 variables
print("\n===== LES 18 VARIABLES DU TEST =====")

for colonne in colonnes:
    print(f"{colonne} = {ligne.iloc[0][colonne]:.6f}")

print("\n===== RESULTAT DE REFERENCE =====")
print(f"NOx prédit par Python : {prediction:.6f}")

# 7. Sauvegarder la ligne pour le test
ligne.to_csv(
    "ligne_test_nox.csv",
    index=False,
    sep=";"
)

print("\nLigne sauvegardée dans ligne_test_nox.csv")
print("Test de référence terminé.")
