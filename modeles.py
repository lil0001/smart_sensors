import copy
import warnings
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
"""Entraînement et évaluation des modèles."""

import numpy as np
import pandas as pd

from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)


def entrainer_modeles(
    modeles,
    X_train,
    y_train,
    X_validation,
    y_validation
):
    """Entraîne les modèles et les évalue sur la validation."""

    resultats = []
    modeles_entraines = {}

    # Transformer y en tableau 1D
    y_train_array = y_train.to_numpy().ravel()
    y_validation_array = y_validation.to_numpy().ravel()

    for nom, modele in modeles.items():

        print(f"\nEntraînement : {nom}")

        # Entraînement uniquement sur les données Train
        modele.fit(X_train, y_train_array)

        # Prédiction sur Validation
        predictions = modele.predict(X_validation)

        # Calcul des indicateurs
        r = np.corrcoef(
            y_validation_array,
            predictions
        )[0, 1]

        r2 = r2_score(y_validation_array, predictions)

        rmse = np.sqrt(
            mean_squared_error(y_validation_array, predictions)
        )

        mae = mean_absolute_error(
            y_validation_array,
            predictions
        )

        biais = np.mean(
            predictions - y_validation_array
        )

        resultats.append({
            "Modele": nom,
            "R": r,
            "R2": r2,
            "RMSE": rmse,
            "MAE": mae,
            "Biais": biais
        })

        modeles_entraines[nom] = modele

    tableau = pd.DataFrame(resultats)

    tableau = tableau.sort_values(
        by="RMSE",
        ascending=True
    )

    return modeles_entraines, tableau

class Lineaire:
    """Modèle de référence par moindres carrés."""

    def fit(self, X, y):
        A = np.c_[np.ones(len(X)), np.asarray(X, float)]
        self.coef, *_ = np.linalg.lstsq(
            A,
            np.asarray(y, float).ravel(),
            rcond=None
        )
        return self

    def predict(self, X):
        A = np.c_[np.ones(len(X)), np.asarray(X, float)]
        return A @ self.coef

    @property
    def n_parametres(self):
        return self.coef.size


class MLP(RegressorMixin, BaseEstimator):
    """MLP avec arrêt anticipé sur la validation chronologique."""

    def __init__(
        self,
        cachees=11,
        graine=0,
        epoques_max=400,
        patience=40
    ):
        self.cachees = cachees
        self.graine = graine
        self.epoques_max = epoques_max
        self.patience = patience

    def fit(self, X_a, y_a, X_v, y_v):

        # Normalisation calculée uniquement sur Train
        self.sx = StandardScaler().fit(np.asarray(X_a, float))
        self.sy = StandardScaler().fit(
            np.asarray(y_a, float).reshape(-1, 1)
        )

        A = self.sx.transform(np.asarray(X_a, float))
        V = self.sx.transform(np.asarray(X_v, float))

        ya = self.sy.transform(
            np.asarray(y_a, float).reshape(-1, 1)
        ).ravel()

        yv = self.sy.transform(
            np.asarray(y_v, float).reshape(-1, 1)
        ).ravel()

        reseau = MLPRegressor(
            hidden_layer_sizes=(self.cachees,),
            activation="tanh",
            solver="adam",
            learning_rate_init=0.004,
            batch_size=64,
            alpha=1e-4,
            random_state=self.graine
        )

        self.courbe = []
        meilleur = np.inf
        attente = 0
        poids = None

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)

            for _ in range(self.epoques_max):

                reseau.partial_fit(A, ya)

                err = float(
                    np.mean((reseau.predict(V) - yv) ** 2)
                )

                self.courbe.append(err)

                if err < meilleur - 1e-5:
                    meilleur = err
                    attente = 0

                    poids = (
                        copy.deepcopy(reseau.coefs_),
                        copy.deepcopy(reseau.intercepts_)
                    )

                else:
                    attente += 1

                    if attente >= self.patience:
                        break

        # Restaurer les meilleurs poids
        reseau.coefs_, reseau.intercepts_ = poids

        self.reseau = reseau
        self.meilleure_epoque = int(
            np.argmin(self.courbe)
        ) + 1

        return self

    def predict(self, X):
        brut = self.reseau.predict(
            self.sx.transform(np.asarray(X, float))
        )

        return self.sy.inverse_transform(
            brut.reshape(-1, 1)
        ).ravel()

    @property
    def n_parametres(self):
        return int(
            sum(c.size for c in self.reseau.coefs_)
            + sum(b.size for b in self.reseau.intercepts_)
        )
