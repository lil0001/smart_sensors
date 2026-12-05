
"""Entraînement et sauvegarde du modèle MLP NOx."""

import joblib
import pandas as pd

from simulateurs import ChemineeNOx
from pretraitement import nettoyer_donnees
from validation import separer_donnees
from modeles import MLP


def entrainer_et_sauvegarder():

    print("1. Génération des données...")

    procede = ChemineeNOx()
    donnees = procede.generer(
        n=4300,
        graine=0,
        anomalies=True
    )

    X = donnees.X.copy()
    y = donnees.y_mesure.copy()

    print("2. Nettoyage des données...")

    X_propre = nettoyer_donnees(X)
    y_propre = nettoyer_donnees(y)

    donnees_alignees = pd.concat(
        [X_propre, y_propre],
        axis=1
    ).dropna()

    X_aligne = donnees_alignees[X.columns]
    y_aligne = donnees_alignees[y.columns]

    print("Nombre de lignes :", len(X_aligne))

    print("3. Séparation chronologique...")

    (
        X_train,
        y_train,
        X_validation,
        y_validation,
        X_controle,
        y_controle
    ) = separer_donnees(X_aligne, y_aligne)

    print("Train :", len(X_train))
    print("Validation :", len(X_validation))
    print("Contrôle :", len(X_controle))

    print("4. Entraînement du MLP...")

    modele = MLP(
        cachees=11,
        graine=0,
        epoques_max=400,
        patience=40
    )

    modele.fit(
        X_train,
        y_train,
        X_validation,
        y_validation
    )

    print("Meilleure époque :", modele.meilleure_epoque)
    print("Nombre de paramètres :", modele.n_parametres)

    print("5. Sauvegarde du modèle...")

    joblib.dump(
        {
            "modele": modele,
            "colonnes": list(X.columns)
        },
        "modele_nox.joblib"
    )

    print("Modèle sauvegardé : modele_nox.joblib")
    print("Entraînement terminé avec succès.")


if __name__ == "__main__":
    entrainer_et_sauvegarder()
