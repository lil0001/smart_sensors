
"""Séparation chronologique des données."""

def separer_donnees(X, y):
    """45 % apprentissage, 20 % validation, 35 % contrôle."""

    n = len(X)

    limite_train = int(0.45 * n)
    limite_validation = int(0.65 * n)

    X_train = X.iloc[:limite_train]
    y_train = y.iloc[:limite_train]

    X_validation = X.iloc[limite_train:limite_validation]
    y_validation = y.iloc[limite_train:limite_validation]

    X_controle = X.iloc[limite_validation:]
    y_controle = y.iloc[limite_validation:]

    return (
        X_train, y_train,
        X_validation, y_validation,
        X_controle, y_controle
    )

def metriques(y, y_est):
    """Calcule les indicateurs de qualité du modèle."""
    import numpy as np

    y = np.asarray(y, dtype=float).ravel()
    y_est = np.asarray(y_est, dtype=float).ravel()

    ok = ~(np.isnan(y) | np.isnan(y_est))
    y = y[ok]
    y_est = y_est[ok]

    erreur = y - y_est

    return {
        "R": float(np.corrcoef(y, y_est)[0, 1]),
        "RMSE": float(np.sqrt(np.mean(erreur ** 2))),
        "MAE": float(np.mean(np.abs(erreur))),
        "biais": float(np.mean(erreur))
    }


def verdict(m, m_ref, sigma_y, criteres):
    """Vérifie les critères d'acceptation du capteur."""

    import pandas as pd

    lignes = [
        (
            "R",
            m["R"],
            f">= {criteres['R_MIN']}",
            m["R"] >= criteres["R_MIN"]
        ),
        (
            "RMSE",
            m["RMSE"],
            f"<= {criteres['RMSE_MAX']}",
            m["RMSE"] <= criteres["RMSE_MAX"]
        ),
        (
            "Gain RMSE vs linéaire",
            m_ref["RMSE"] / m["RMSE"],
            f">= {criteres['GAIN_MIN']}",
            m_ref["RMSE"] / m["RMSE"] >= criteres["GAIN_MIN"]
        ),
        (
            "|biais| / écart-type",
            abs(m["biais"]) / sigma_y,
            f"<= {criteres['BIAIS_MAX']}",
            abs(m["biais"]) / sigma_y <= criteres["BIAIS_MAX"]
        )
    ]

    return pd.DataFrame(
        lignes,
        columns=["Critère", "Valeur", "Exigence", "OK"]
    )
