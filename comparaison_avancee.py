
"""Comparaison avancée des modèles pour le Soft Sensor NOx."""

import os
import joblib
import pandas as pd
import numpy as np

from simulateurs import ChemineeNOx
from pretraitement import nettoyer_donnees
from validation import separer_donnees, metriques
from regresseurs import creer_regresseurs
from modeles import MLP


# =====================================================
# 1. GENERATION DES DONNEES
# =====================================================

print("\n===== GENERATION DES DONNEES =====")

procede = ChemineeNOx()

donnees = procede.generer(
    n=4300,
    graine=0,
    anomalies=True
)

print("Procédé :", donnees.nom)


# =====================================================
# 2. PRETRAITEMENT
# =====================================================

print("\n===== PRETRAITEMENT =====")

X_propre = nettoyer_donnees(donnees.X)
y_propre = nettoyer_donnees(donnees.y_mesure)

aligne = pd.concat(
    [X_propre, y_propre],
    axis=1
).dropna()

X = aligne[X_propre.columns]
y = aligne[y_propre.columns]

print("Nombre de lignes conservées :", len(X))


# =====================================================
# 3. SEPARATION CHRONOLOGIQUE
# =====================================================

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


# =====================================================
# 4. CREATION DES MODELES CANDIDATS
# =====================================================

print("\n===== CREATION DES MODELES =====")

modeles = creer_regresseurs(graine=0)

# Ajouter le MLP déjà développé dans le projet
modeles["MLP"] = MLP(
    cachees=11,
    graine=0,
    epoques_max=400,
    patience=40
)

# Tableau des résultats
resultats = []


# =====================================================
# 5. ENTRAINEMENT ET EVALUATION VALIDATION
# =====================================================

print("\n===== COMPARAISON SUR VALIDATION =====")

y_train_array = y_train.to_numpy().ravel()
y_validation_array = y_validation.to_numpy().ravel()

modeles_entraines = {}

for nom, modele in modeles.items():

    print(f"\nEntraînement : {nom}")

    # Le MLP utilise Train et Validation pour son arrêt anticipé
    if nom == "MLP":

        modele.fit(
            X_train,
            y_train,
            X_validation,
            y_validation
        )

    else:

        modele.fit(
            X_train,
            y_train_array
        )

    prediction = modele.predict(X_validation)

    mesures = metriques(
        y_validation_array,
        prediction
    )

    resultats.append({
        "Modele": nom,
        **mesures
    })

    modeles_entraines[nom] = modele

    print("Résultats :", mesures)


# =====================================================
# 6. CLASSEMENT SUR VALIDATION
# =====================================================

tableau = pd.DataFrame(resultats)

tableau = tableau.sort_values(
    by="RMSE",
    ascending=True
).reset_index(drop=True)

print("\n===== CLASSEMENT DES MODELES =====")
print(tableau.to_string(index=False))

os.makedirs("resultats", exist_ok=True)

tableau.to_csv(
    "resultats/comparaison_validation.csv",
    index=False,
    sep=";",
    encoding="utf-8-sig"
)


# =====================================================
# 7. SELECTION DU MEILLEUR MODELE
# =====================================================

nom_retenu = tableau.iloc[0]["Modele"]
modele_retenu = modeles_entraines[nom_retenu]

print("\n===== MODELE RETENU =====")
print("Meilleur modèle :", nom_retenu)
print(
    "RMSE validation :",
    tableau.iloc[0]["RMSE"]
)


# =====================================================
# 8. EVALUATION FINALE SUR CONTROLE
# =====================================================

print("\n===== EVALUATION FINALE =====")

# Vérité du simulateur réservée à l'évaluation
verite = donnees.y_vrai.loc[
    X_controle.index,
    "NOx"
].to_numpy()

prediction_finale = modele_retenu.predict(X_controle)

mesures_finales = metriques(
    verite,
    prediction_finale
)

print("Modèle retenu :", nom_retenu)
print("Résultats sur contrôle :", mesures_finales)

# Référence linéaire pour la comparaison finale
modele_lineaire = modeles_entraines["Regression_lineaire"]

prediction_lineaire = modele_lineaire.predict(X_controle)

mesures_lineaires = metriques(
    verite,
    prediction_lineaire
)

print("\nRéférence linéaire sur contrôle :")
print(mesures_lineaires)


# =====================================================
# 9. SAUVEGARDE DU MODELE RETENU
# =====================================================

joblib.dump(
    {
        "modele": modele_retenu,
        "colonnes": list(X.columns),
        "nom_modele": nom_retenu
    },
    "modele_nox_selectionne.joblib"
)

print("\nModèle sélectionné sauvegardé.")
print("Fichier : modele_nox_selectionne.joblib")

print("\n===== COMPARAISON TERMINEE =====")
