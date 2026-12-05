"""Configuration du capteur logiciel pour le procédé NOx."""

# Procédé étudié
CAS = "nox"

# Graine aléatoire : à remplacer par votre numéro d'étudiant
GRAINE = 0

# Configuration temporelle
RETARDS = None
RETARDS_COMMUNS = [0]
DECALAGE_CIBLE = 0

# Critères d'acceptation du capteur
R_MIN = 0.90
RMSE_MAX = 15.0
GAIN_MIN = 1.05
BIAIS_MAX = 0.20