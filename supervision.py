
"""Surveillance des entrées du Soft Sensor NOx."""

import numpy as np
import pandas as pd


def verifier_entrees(X, colonnes_attendues):
    """
    Vérifie la validité des variables avant prédiction.

    Retourne un dictionnaire contenant :
    - statut : VALIDES ou INVALIDES
    - problemes : liste des problèmes détectés
    """

    problemes = []

    # Vérifier que les données sont un DataFrame
    if not isinstance(X, pd.DataFrame):
        return {
            "statut": "INVALIDES",
            "problemes": ["Les entrées doivent être un DataFrame pandas."]
        }

    # Vérifier les colonnes attendues
    colonnes_manquantes = [
        col for col in colonnes_attendues
        if col not in X.columns
    ]

    if colonnes_manquantes:
        problemes.append(
            "Colonnes manquantes : "
            + ", ".join(colonnes_manquantes)
        )

    if problemes:
        return {
            "statut": "INVALIDES",
            "problemes": problemes
        }

    # Garder les colonnes dans le bon ordre
    X_verifie = X[colonnes_attendues].copy()

    # Vérifier les valeurs numériques
    for col in colonnes_attendues:
        X_verifie[col] = pd.to_numeric(
            X_verifie[col],
            errors="coerce"
        )

    # Détecter les valeurs manquantes
    if X_verifie.isna().any().any():
        problemes.append("Présence de valeurs manquantes ou non numériques.")

    # Détecter les valeurs infinies
    # Détecter les valeurs infinies
    if np.isinf(X_verifie.to_numpy(dtype=float)).any():
        problemes.append("Présence de valeurs infinies.")
    

    statut = "VALIDES" if not problemes else "INVALIDES"

    return {
        "statut": statut,
        "problemes": problemes
    }

def calculer_limites(X_train):
    """
    Calcule les limites de surveillance à partir
    des seules données d'entraînement.
    """

    X_train = X_train.astype(float)

    moyenne = X_train.mean()
    ecart_type = X_train.std(ddof=0)

    limites = pd.DataFrame(index=X_train.columns)

    limites["moyenne"] = moyenne
    limites["ecart_type"] = ecart_type
    limites["limite_basse"] = moyenne - 3 * ecart_type
    limites["limite_haute"] = moyenne + 3 * ecart_type

    return limites


def detecter_hors_domaine(X, limites):
    """
    Détecte les valeurs situées en dehors des limites
    calculées sur les données d'entraînement.
    """

    alertes = []

    for col in limites.index:

        if col not in X.columns:
            alertes.append(f"Colonne absente : {col}")
            continue

        valeurs = pd.to_numeric(X[col], errors="coerce")

        for index, valeur in valeurs.items():

            if pd.isna(valeur) or not np.isfinite(valeur):
                continue

            basse = limites.loc[col, "limite_basse"]
            haute = limites.loc[col, "limite_haute"]

            if valeur < basse or valeur > haute:

                alertes.append(
                    f"{col} : valeur {valeur:.4f} "
                    f"hors limites [{basse:.4f}, {haute:.4f}] "
                    f"(ligne {index})"
                )

    statut = "HORS_DOMAINE" if alertes else "DANS_DOMAINE"

    return {
        "statut": statut,
        "alertes": alertes
    }

def surveiller_predictions(y_mesure, y_predit, rmse_max=15.0):
    """
    Surveille les performances du Soft Sensor
    lorsque les mesures réelles sont disponibles.
    """

    y_mesure = np.asarray(y_mesure, dtype=float).ravel()
    y_predit = np.asarray(y_predit, dtype=float).ravel()

    if len(y_mesure) != len(y_predit):
        raise ValueError(
            "Les mesures et prédictions doivent avoir la même taille."
        )

    if len(y_mesure) == 0:
        raise ValueError("Aucune donnée disponible.")

    if not np.isfinite(y_mesure).all():
        raise ValueError("Les mesures contiennent des valeurs invalides.")

    if not np.isfinite(y_predit).all():
        raise ValueError("Les prédictions contiennent des valeurs invalides.")

    erreur = y_mesure - y_predit

    rmse = float(np.sqrt(np.mean(erreur ** 2)))
    mae = float(np.mean(np.abs(erreur)))
    biais = float(np.mean(erreur))

    statut = "NORMAL" if rmse <= rmse_max else "ALERTE"

    return {
        "RMSE": rmse,
        "MAE": mae,
        "biais": biais,
        "statut": statut
    }

def superviser_modele(
    X,
    colonnes_attendues,
    limites,
    y_mesure=None,
    y_predit=None
):
    """
    Effectue une surveillance globale du Soft Sensor.
    """

    # 1. Vérification des entrées
    verification = verifier_entrees(
        X,
        colonnes_attendues
    )

    resultat = {
        "verification_entrees": verification,
        "surveillance_domaine": None,
        "surveillance_predictions": None,
        "statut_global": "ALERTE"
    }

    # Ne pas poursuivre si les entrées sont invalides
    if verification["statut"] != "VALIDES":
        return resultat

    # 2. Détection hors domaine
    domaine = detecter_hors_domaine(
        X[colonnes_attendues],
        limites
    )

    resultat["surveillance_domaine"] = domaine

    # 3. Surveillance des prédictions si mesures disponibles
    if y_mesure is not None and y_predit is not None:

        predictions = surveiller_predictions(
            y_mesure,
            y_predit
        )

        resultat["surveillance_predictions"] = predictions

    # 4. Détermination du statut global
    domaine_ok = domaine["statut"] == "DANS_DOMAINE"

    predictions_ok = (
        resultat["surveillance_predictions"] is None
        or resultat["surveillance_predictions"]["statut"] == "NORMAL"
    )

    if domaine_ok and predictions_ok:
        resultat["statut_global"] = "NORMAL"

    return resultat
