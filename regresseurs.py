
"""Définition des algorithmes de régression."""

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.ensemble import HistGradientBoostingRegressor


def creer_regresseurs(graine=0):
    """Construit les modèles candidats."""

    modeles = {
        "Regression_lineaire": make_pipeline(
            StandardScaler(),
            LinearRegression()
        ),

        "Ridge": make_pipeline(
            StandardScaler(),
            Ridge(alpha=1.0)
        ),

        "Random_Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=3,
            random_state=graine,
            n_jobs=-1
        ),

        "Extra_Trees": ExtraTreesRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=3,
            random_state=graine,
            n_jobs=-1
        ),

        "Gradient_Boosting": HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=graine
        )
    }

    return modeles
