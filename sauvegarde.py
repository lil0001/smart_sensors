
"""Sauvegarde des résultats du Soft Sensor."""

import os
import pandas as pd


def sauvegarder_resultats(
    metriques_lineaire,
    metriques_mlp,
    tableau_verdict,
    y_reel,
    y_estime,
    dossier="resultats"
):
    os.makedirs(dossier, exist_ok=True)

    # 1. Métriques des deux modèles
    comparaison = pd.DataFrame([
        {"Modele": "Lineaire", **metriques_lineaire},
        {"Modele": "MLP", **metriques_mlp}
    ])

    comparaison.to_csv(
        os.path.join(dossier, "metriques_modeles.csv"),
        index=False,
        sep=";",
        encoding="utf-8-sig"
    )

    # 2. Tableau des critères
    tableau_verdict.to_csv(
        os.path.join(dossier, "criteres_acceptation.csv"),
        index=False,
        sep=";",
        encoding="utf-8-sig"
    )

    # 3. Valeurs réelles et prédites
    predictions = pd.DataFrame({
        "NOx_reel": y_reel,
        "NOx_predit": y_estime,
        "Residus": y_reel - y_estime
    })

    predictions.to_csv(
        os.path.join(dossier, "predictions_controle.csv"),
        index=False,
        sep=";",
        encoding="utf-8-sig"
    )

    print("\n--- Sauvegarde terminee ---")
    print("metriques_modeles.csv")
    print("criteres_acceptation.csv")
    print("predictions_controle.csv")
