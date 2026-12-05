
"""Analyse de la robustesse du Soft Sensor NOx."""

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from simulateurs import ChemineeNOx
from pretraitement import nettoyer_donnees
from validation import separer_donnees, metriques


# --------------------------------------------------
# 1. GENERATION DES DONNEES
# --------------------------------------------------

print("\n===== GENERATION DES DONNEES =====")

donnees = ChemineeNOx().generer(
    n=4300,
    graine=0,
    anomalies=True
)


# --------------------------------------------------
# 2. PRETRAITEMENT
# --------------------------------------------------

print("\n===== PRETRAITEMENT =====")

X_nettoye = nettoyer_donnees(donnees.X)
y_nettoye = nettoyer_donnees(donnees.y_mesure)

df = pd.concat(
    [X_nettoye, y_nettoye],
    axis=1
).dropna()

X = df[donnees.X.columns]
y = df[donnees.y_mesure.columns[0]]

print("Nombre de lignes conservées :", len(df))


# --------------------------------------------------
# 3. SEPARATION DES DONNEES
# --------------------------------------------------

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


# --------------------------------------------------
# 4. CHARGEMENT DU MODELE
# --------------------------------------------------

print("\n===== CHARGEMENT DU MODELE =====")

fichier_modele = Path("modele_nox_selectionne.joblib")

if not fichier_modele.exists():
    raise FileNotFoundError(
        "Modèle sélectionné introuvable. "
        "Exécutez comparaison_avancee.py."
    )

artefact = joblib.load(fichier_modele)

modele = artefact["modele"]
colonnes = artefact["colonnes"]

X_validation = X_validation[colonnes]

print("Modèle chargé :", artefact.get("nom", "MLP"))


# --------------------------------------------------
# 5. PERFORMANCE DE REFERENCE
# --------------------------------------------------

print("\n===== PERFORMANCE INITIALE =====")

y_reference = donnees.y_vrai.loc[
    X_validation.index,
    "NOx"
]

prediction_initiale = modele.predict(X_validation)

metriques_initiales = metriques(
    y_reference,
    prediction_initiale
)

print(metriques_initiales)


# --------------------------------------------------
# 6. TESTS DE ROBUSTESSE
# --------------------------------------------------

print("\n===== TESTS DE ROBUSTESSE =====")

niveaux_bruit = [0.01, 0.03, 0.05, 0.10]

graine = np.random.default_rng(0)

resultats = []

# Ecart-type de chaque variable calculé sur le train
ecarts_types = X_train[colonnes].std()

for niveau in niveaux_bruit:

    print(f"Test avec bruit de {niveau * 100:.0f} %")

    X_perturbe = X_validation.copy()

    bruit = graine.normal(
        loc=0,
        scale=niveau,
        size=X_perturbe.shape
    )

    bruit = bruit * ecarts_types.to_numpy()

    X_perturbe = X_perturbe + bruit

    prediction = modele.predict(X_perturbe)

    m = metriques(
        y_reference,
        prediction
    )

    resultats.append({
        "Bruit": niveau * 100,
        "R": m["R"],
        "RMSE": m["RMSE"],
        "MAE": m["MAE"],
        "Biais": m["biais"]
    })

    print("RMSE :", round(m["RMSE"], 4))
    print("MAE :", round(m["MAE"], 4))


# --------------------------------------------------
# 7. TABLEAU DES RESULTATS
# --------------------------------------------------

df_resultats = pd.DataFrame(resultats)

print("\n===== TABLEAU DE ROBUSTESSE =====")
print(df_resultats.to_string(index=False))


# --------------------------------------------------
# 8. SAUVEGARDE
# --------------------------------------------------

dossier = Path("resultats")
dossier.mkdir(exist_ok=True)

df_resultats.to_csv(
    dossier / "robustesse.csv",
    sep=";",
    index=False
)


# --------------------------------------------------
# 9. GRAPHIQUE
# --------------------------------------------------

plt.figure(figsize=(9, 5))

plt.plot(
    df_resultats["Bruit"],
    df_resultats["RMSE"],
    marker="o",
    label="RMSE après perturbation"
)

plt.axhline(
    metriques_initiales["RMSE"],
    linestyle="--",
    label="RMSE initial"
)

plt.xlabel("Niveau de bruit (%)")
plt.ylabel("RMSE")
plt.title("Robustesse du Soft Sensor NOx")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    dossier / "09_robustesse.png",
    dpi=300
)

plt.show()

print("\nAnalyse de robustesse terminée.")
print("Fichiers enregistrés dans resultats/.")
