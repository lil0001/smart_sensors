
"""Nettoyage des données selon le tutoriel Soft Sensor."""

import numpy as np
import pandas as pd

from simulateurs import TAG_INVALIDE

K_MAD = 1.4826


def marquer_invalides(df, tag=TAG_INVALIDE):
    """Remplace les valeurs invalides par NaN."""
    propre = df.astype(float).copy()
    propre = propre.replace(tag, np.nan)
    propre = propre.replace([np.inf, -np.inf], np.nan)
    return propre


def hampel_glissant(x, fenetre=41, k=6.0):
    """Détecteur de Hampel glissant."""
    s = pd.Series(np.asarray(x, dtype=float))

    med = s.rolling(
        fenetre,
        center=True,
        min_periods=5
    ).median()

    ecart = (s - med).abs()

    mad = K_MAD * ecart.rolling(
        fenetre,
        center=True,
        min_periods=5
    ).median()

    plancher = 0.5 * K_MAD * np.nanmedian(
        np.abs(s - s.median())
    )

    return (
        ecart > k * np.maximum(mad, max(plancher, 1e-12))
    ).to_numpy()


def reparer(df, longueur_max=3):
    """Interpole les trous courts et conserve les trous longs."""
    sortie = df.copy()

    for col in sortie.columns:
        manque = sortie[col].isna()

        bloc = (manque != manque.shift()).cumsum()
        taille = manque.groupby(bloc).transform("sum")

        interp = sortie[col].interpolate(
            limit_area="inside"
        )

        court = manque & (taille <= longueur_max)

        sortie.loc[court, col] = interp[court]

    return sortie


def nettoyer_donnees(df):
    """Tags invalides -> Hampel glissant -> réparation."""

    propre = marquer_invalides(df)

    for col in propre.columns:
        detectes = hampel_glissant(propre[col])

        propre.loc[detectes, col] = np.nan

    return reparer(propre)
