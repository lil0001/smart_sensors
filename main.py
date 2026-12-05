"""Point d'entrée du projet Soft Sensor NOx."""
import pandas as pd
import numpy as np

from modeles import Lineaire, MLP
from validation import metriques, verdict
from simulateurs import ChemineeNOx

# Création du simulateur
simulateur = ChemineeNOx()

# Génération des données
donnees = simulateur.generer(
    n=4300,
    graine=0,
    anomalies=True
)

# Vérification des données
print("Procédé :", donnees.nom)
print("Dimensions de X :", donnees.X.shape)
print("Dimensions de y_mesure :", donnees.y_mesure.shape)

print("\nAperçu des entrées :")
print(donnees.X.head())

print("\nAperçu de la sortie :")
print(donnees.y_mesure.head())
import numpy as np

# Comptage des valeurs manquantes
print("\n--- Valeurs manquantes ---")
print("X :", donnees.X.isna().sum().sum())
print("y_mesure :", donnees.y_mesure.isna().sum().sum())

# Comptage des valeurs invalides (-9999)
print("\n--- Valeurs invalides ---")
print("X :", (donnees.X == -9999).sum().sum())
print("y_mesure :", (donnees.y_mesure == -9999).sum().sum())

# Statistiques descriptives
print("\n--- Statistiques de NOx ---")
print(donnees.y_mesure.describe())


from pretraitement import nettoyer_donnees

# Nettoyage selon le tutoriel
X_nettoye = nettoyer_donnees(donnees.X)
y_nettoye = nettoyer_donnees(donnees.y_mesure)

print("\n--- Résultat du nettoyage Hampel ---")
print("Dimensions X :", X_nettoye.shape)
print("Dimensions y :", y_nettoye.shape)

print("NaN restants dans X :", X_nettoye.isna().sum().sum())
print("NaN restants dans y :", y_nettoye.isna().sum().sum())

# Alignement : conserver uniquement les lignes complètes
aligne = pd.concat(
    [X_nettoye, y_nettoye],
    axis=1
).dropna()

X_propre = aligne[X_nettoye.columns]
y_propre = aligne[y_nettoye.columns]

print("\n--- Après alignement ---")
print("X :", X_propre.shape)
print("y :", y_propre.shape)
print("Lignes conservées :", len(aligne))


from validation import separer_donnees

(
    X_train, y_train,
    X_validation, y_validation,
    X_controle, y_controle
) = separer_donnees(X_propre, y_propre)

print("\n--- Séparation chronologique ---")
print("Train :", X_train.shape)
print("Validation :", X_validation.shape)
print("Contrôle :", X_controle.shape)




# =========================================================
# ETAPE 4 : MODELE LINEAIRE
# =========================================================

print("\n--- ETAPE 4 : Modele lineaire ---")

lin = Lineaire().fit(X_train, y_train)

p_lin_validation = lin.predict(X_validation)
m_lin_validation = metriques(
    y_validation,
    p_lin_validation
)

print("Nombre de parametres :", lin.n_parametres)
print("Resultats validation :", m_lin_validation)


# =========================================================
# ETAPE 5 : MODELE MLP
# =========================================================

print("\n--- ETAPE 5 : Modele MLP ---")

mlp = MLP(
    cachees=11,
    graine=0,
    epoques_max=400,
    patience=40
)

mlp.fit(
    X_train,
    y_train,
    X_validation,
    y_validation
)

p_mlp_validation = mlp.predict(X_validation)

m_mlp_validation = metriques(
    y_validation,
    p_mlp_validation
)

print("Architecture : 18-11-1")
print("Nombre de parametres :", mlp.n_parametres)
print("Meilleure epoque :", mlp.meilleure_epoque)
print("Resultats validation :", m_mlp_validation)


# =========================================================
# ETAPE 6 : CHOIX DU MODELE
# =========================================================

print("\n--- ETAPE 6 : Choix du modele ---")

if m_mlp_validation["RMSE"] < m_lin_validation["RMSE"]:
    modele = mlp
    nom_modele = "MLP"
else:
    modele = lin
    nom_modele = "Lineaire"

print("Modele retenu :", nom_modele)


# =========================================================
# EVALUATION FINALE SUR LE CONTROLE
# =========================================================

print("\n--- Evaluation finale sur Controle ---")

p_lin = lin.predict(X_controle)
p_mlp = mlp.predict(X_controle)

# Verite du simulateur : evaluation uniquement
verite = donnees.y_vrai.loc[
    X_controle.index, "NOx"
].to_numpy()

prediction = modele.predict(X_controle)

m_final = metriques(verite, prediction)
m_reference = metriques(verite, p_lin)

criteres = {
    "R_MIN": 0.90,
    "RMSE_MAX": 15.0,
    "GAIN_MIN": 1.05,
    "BIAIS_MAX": 0.20
}

tableau_verdict = verdict(
    m_final,
    m_reference,
    float(np.std(verite)),
    criteres
)

print("Modele retenu :", nom_modele)
print("Metriques finales :", m_final)

print("\n--- Tableau des criteres ---")
print(tableau_verdict.to_string(index=False))

# =========================================================
# ETAPE 7 : CREATION DES FIGURES
# =========================================================

from figures import creer_figures

print("\n--- ETAPE 7 : Creation des figures ---")

creer_figures(
    y_reel=verite,
    y_estime=prediction,
    courbe=mlp.courbe,
    dossier="resultats"
)

# =========================================================
# ETAPE 8 : SAUVEGARDE DES RESULTATS
# =========================================================

from sauvegarde import sauvegarder_resultats

sauvegarder_resultats(
    metriques_lineaire=m_reference,
    metriques_mlp=m_final,
    tableau_verdict=tableau_verdict,
    y_reel=verite,
    y_estime=prediction,
    dossier="resultats"
)