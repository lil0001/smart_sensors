
"""Visualisation des résultats du Soft Sensor NOx."""

import os
import numpy as np
import matplotlib.pyplot as plt


def creer_figures(y_reel, y_estime, courbe, dossier="resultats"):
    """Crée et sauvegarde les figures du modèle."""

    os.makedirs(dossier, exist_ok=True)

    y_reel = np.asarray(y_reel, dtype=float).ravel()
    y_estime = np.asarray(y_estime, dtype=float).ravel()

    # Supprimer les éventuelles valeurs non finies
    ok = np.isfinite(y_reel) & np.isfinite(y_estime)
    y_reel = y_reel[ok]
    y_estime = y_estime[ok]

    residus = y_reel - y_estime

    # -------------------------------------------------
    # FIGURE 1 : Valeurs réelles vs valeurs prédites
    # -------------------------------------------------

    plt.figure(figsize=(8, 6))

    plt.scatter(y_reel, y_estime, alpha=0.5)

    minimum = min(y_reel.min(), y_estime.min())
    maximum = max(y_reel.max(), y_estime.max())

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--"
    )

    plt.xlabel("NOx réel")
    plt.ylabel("NOx prédit")
    plt.title("NOx : valeurs réelles vs prédictions")
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        os.path.join(dossier, "01_reel_vs_predit.png"),
        dpi=300
    )
    plt.close()

    # -------------------------------------------------
    # FIGURE 2 : Courbe d'apprentissage
    # -------------------------------------------------

    plt.figure(figsize=(8, 5))

    plt.plot(
        range(1, len(courbe) + 1),
        courbe
    )

    plt.xlabel("Époque")
    plt.ylabel("Erreur quadratique de validation normalisée")
    plt.title("Courbe d'apprentissage du MLP")
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        os.path.join(dossier, "02_courbe_apprentissage.png"),
        dpi=300
    )
    plt.close()

    # -------------------------------------------------
    # FIGURE 3 : Distribution des résidus
    # -------------------------------------------------

    plt.figure(figsize=(8, 5))

    plt.hist(residus, bins=30)

    plt.axvline(0, linestyle="--")

    plt.xlabel("Résidu (NOx réel - NOx prédit)")
    plt.ylabel("Fréquence")
    plt.title("Distribution des erreurs de prédiction")
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        os.path.join(dossier, "03_distribution_residus.png"),
        dpi=300
    )
    plt.close()

    print("\n--- Figures créées ---")
    print("01_reel_vs_predit.png")
    print("02_courbe_apprentissage.png")
    print("03_distribution_residus.png")
    print("Dossier :", dossier)
