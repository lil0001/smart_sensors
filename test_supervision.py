
import pandas as pd

from simulateurs import ChemineeNOx
from pretraitement import nettoyer_donnees
from validation import separer_donnees

from supervision import (
    calculer_limites,
    detecter_hors_domaine
)


# 1. Génération des données NOx
donnees = ChemineeNOx().generer(
    n=4300,
    graine=0,
    anomalies=True
)

# 2. Prétraitement
X = nettoyer_donnees(donnees.X)
y = nettoyer_donnees(donnees.y_mesure)

df = pd.concat([X, y], axis=1).dropna()

X = df[donnees.X.columns]
y = df[donnees.y_mesure.columns]

# 3. Séparation chronologique
X_train, _, X_validation, _, _, _ = separer_donnees(X, y)

print("Train :", len(X_train))
print("Validation :", len(X_validation))

# 4. Calcul des limites sur le train uniquement
limites = calculer_limites(X_train)

print("\n===== LIMITES DE SURVEILLANCE =====")
print(limites)

# 5. Test avec une entrée normale
entree_normale = X_validation.iloc[[0]].copy()

resultat_normal = detecter_hors_domaine(
    entree_normale,
    limites
)

print("\n===== TEST ENTREE NORMALE =====")
print(resultat_normal)

# 6. Test avec une valeur volontairement inhabituelle
entree_anormale = X_validation.iloc[[0]].copy()

entree_anormale["FO1"] = (
    limites.loc["FO1", "limite_haute"]
    + 10 * limites.loc["FO1", "ecart_type"]
)

resultat_anormal = detecter_hors_domaine(
    entree_anormale,
    limites
)

print("\n===== TEST ENTREE HORS DOMAINE =====")
print(resultat_anormal)

from supervision import surveiller_predictions

print("\n===== SURVEILLANCE DES PREDICTIONS =====")

y_mesure = [100, 120, 140, 160, 180]
y_predit = [102, 118, 142, 158, 181]

resultat = surveiller_predictions(
    y_mesure,
    y_predit
)

print(resultat)

from supervision import superviser_modele

print("\n===== SUPERVISION GLOBALE =====")

resultat_global = superviser_modele(
    X=entree_normale,
    colonnes_attendues=list(X_train.columns),
    limites=limites,
    y_mesure=[100, 120, 140, 160, 180],
    y_predit=[102, 118, 142, 158, 181]
)

print(resultat_global)
