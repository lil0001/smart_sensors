
"""Application Streamlit du Soft Sensor NOx."""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from supervision import (
    verifier_entrees,
    detecter_hors_domaine,
    superviser_modele
)

from pathlib import Path


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Soft Sensor NOx",
    page_icon="🏭",
    layout="wide"
)

# --------------------------------------------------
# DESIGN PROFESSIONNEL
# --------------------------------------------------

st.markdown("""
<style>

/* Fond général */
.stApp {
    background-color: #f4f7fb;
}

/* Zone principale */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Titres */
h1 {
    color: #12304a;
    font-weight: 800;
}

h2, h3 {
    color: #1d405c;
}

/* Menu latéral */
section[data-testid="stSidebar"] {
    background-color: #102b42;
}

section[data-testid="stSidebar"] * {
    color: white !important;
}

/* Cartes de métriques */
div[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #e1e8f0;
    padding: 18px;
    border-radius: 12px;
    box-shadow: 0 3px 10px rgba(0,0,0,0.04);
}

/* Boutons */
.stButton > button,
.stDownloadButton > button,
.stFormSubmitButton > button {
    background-color: #176b87;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 600;
    padding: 0.65rem 1rem;
}

.stButton > button:hover,
.stDownloadButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #0f526b;
    color: white;
    border: none;
}

/* Tableaux */
div[data-testid="stDataFrame"] {
    background-color: white;
    border-radius: 10px;
}

/* Séparateurs */
hr {
    border-color: #dce5ed;
}

</style>
""", unsafe_allow_html=True)


DOSSIER_RESULTATS = Path("resultats")

FICHIER_METRIQUES = DOSSIER_RESULTATS / "metriques_modeles.csv"
FICHIER_CRITERES = DOSSIER_RESULTATS / "criteres_acceptation.csv"
FICHIER_MODELE = Path("modele_nox.joblib")
FICHIER_COMPARAISON = DOSSIER_RESULTATS / "comparaison_validation.csv"
FICHIER_IMPORTANCE = DOSSIER_RESULTATS / "importance_variables.csv"

FIGURE_IMPORTANCE = DOSSIER_RESULTATS / "07_importance_variables.png"
FICHIER_PDP = DOSSIER_RESULTATS / "dependance_partielle.csv"

FIGURE_PDP = DOSSIER_RESULTATS / "08_dependance_partielle.png"
FICHIER_ROBUSTESSE = DOSSIER_RESULTATS / "robustesse.csv"
FIGURE_ROBUSTESSE = DOSSIER_RESULTATS / "09_robustesse.png"
FICHIER_LIMITES_SUPERVISION = (
    DOSSIER_RESULTATS / "limites_supervision.csv"
)
FIGURES_COMPARAISON = [
    "04_comparaison_rmse.png",
    "05_comparaison_mae.png",
    "06_comparaison_r.png"
]

FIGURES = [
    "01_reel_vs_predit.png",
    "02_courbe_apprentissage.png",
    "03_distribution_residus.png"
]


# --------------------------------------------------
# CHARGEMENT DU MODELE
# --------------------------------------------------

@st.cache_resource
def charger_modele():

    donnees = joblib.load(FICHIER_MODELE)

    modele = donnees["modele"]
    colonnes = donnees["colonnes"]

    return modele, colonnes


# --------------------------------------------------
# TITRE
# --------------------------------------------------


st.markdown("""
<div style="
    background: linear-gradient(120deg, #102b42, #176b87);
    padding: 28px;
    border-radius: 16px;
    color: white;
    margin-bottom: 25px;
">
    <div style="font-size: 14px; opacity: 0.85;">
        INDUSTRIAL INTELLIGENCE • MACHINE LEARNING
    </div>
    <h1 style="color: white; margin-bottom: 8px;">
        🏭 Soft Sensor NOx
    </h1>
    <div style="font-size: 17px;">
        Système intelligent d'estimation de la concentration
        de NOx à partir de 18 variables du procédé.
    </div>
</div>
""", unsafe_allow_html=True)

st.divider()


# --------------------------------------------------
# NAVIGATION
# --------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choisir une page :",
    [
        "Accueil",
        "Prédiction NOx",
        "Prédiction CSV",
        "Performances",
        "Visualisations",
        "Critères d'acceptation",
        "Comparaison des modèles",
        "Interprétabilité du modèle",
        "Robustesse du modèle",
        "Supervision du modèle"
    ]
)

# --------------------------------------------------
# ACCUEIL
# --------------------------------------------------

if page == "Accueil":

    st.header("Présentation du projet")

    col1, col2, col3 = st.columns(3)

    col1.metric("Procédé étudié", "NOx")
    col2.metric("Variables d'entrée", "18")
    col3.metric("Modèle principal", "MLP")

    st.subheader("Description")

    st.write(
        """
        Le projet consiste à développer un capteur logiciel
        capable de prédire la concentration de NOx à partir
        des variables disponibles du procédé industriel.

        Le modèle principal est un réseau de neurones
        artificiels de type MLP avec une architecture 18-11-1.
        """
    )

    st.subheader("Méthodologie")

    st.write(
        """
        1. Génération des données du procédé.
        2. Nettoyage des données.
        3. Séparation chronologique des données.
        4. Entraînement du modèle linéaire et du MLP.
        5. Évaluation sur les données de contrôle.
        6. Vérification des critères d'acceptation.
        7. Déploiement du modèle dans une application web.
        """
    )


# --------------------------------------------------
# PREDICTION NOX
# --------------------------------------------------

elif page == "Prédiction NOx":

    st.header("Prédiction de la concentration de NOx")

    st.write(
        """
        Saisissez les valeurs mesurées des 18 variables
        du procédé, puis lancez la prédiction.
        """
    )

    if not FICHIER_MODELE.exists():

        st.error(
            "Modèle introuvable. Exécutez d'abord "
            "python entrainer_modele.py."
        )

    else:

        modele, colonnes = charger_modele()

        st.info(
            "Les valeurs saisies doivent correspondre "
            "aux mesures réelles du procédé et à leurs unités."
        )

        with st.form("formulaire_prediction"):

            st.subheader("Variables FO")

            valeurs = {}

            colonnes_fo = [
                col for col in colonnes if col.startswith("FO")
            ]

            colonnes_fg = [
                col for col in colonnes if col.startswith("FG")
            ]

            blocs_fo = st.columns(3)

            for i, nom in enumerate(colonnes_fo):
                with blocs_fo[i % 3]:
                    valeurs[nom] = st.number_input(
                        nom,
                        value=0.0,
                        format="%.4f",
                        key=f"input_{nom}"
                    )

            st.divider()

            st.subheader("Variables FG")

            blocs_fg = st.columns(3)

            for i, nom in enumerate(colonnes_fg):
                with blocs_fg[i % 3]:
                    valeurs[nom] = st.number_input(
                        nom,
                        value=0.0,
                        format="%.4f",
                        key=f"input_{nom}"
                    )

            lancer = st.form_submit_button(
                "Calculer la prédiction NOx",
                use_container_width=True
            )

        if lancer:

            X_nouveau = pd.DataFrame(
                [[valeurs[col] for col in colonnes]],
                columns=colonnes
            )

            if not np.isfinite(X_nouveau.to_numpy()).all():

                st.error(
                    "Les valeurs saisies doivent être finies."
                )

            else:

                prediction = modele.predict(X_nouveau)[0]

                st.success("Prédiction réalisée avec succès.")

                st.metric(
                    "Concentration NOx estimée",
                    f"{prediction:.4f}"
                )

                st.caption(
                    "Résultat calculé par le modèle MLP entraîné."
                )


# --------------------------------------------------
# PERFORMANCES
# --------------------------------------------------

elif page == "Performances":

    st.header("Performances des modèles")

    if FICHIER_METRIQUES.exists():

        df = pd.read_csv(FICHIER_METRIQUES, sep=";")

        st.dataframe(df, use_container_width=True)

        if "Modele" in df.columns:

            mlp = df[df["Modele"] == "MLP"]

            if not mlp.empty:

                valeurs = mlp.iloc[0]

                c1, c2, c3, c4 = st.columns(4)

                c1.metric("R", f"{valeurs['R']:.4f}")
                c2.metric("RMSE", f"{valeurs['RMSE']:.4f}")
                c3.metric("MAE", f"{valeurs['MAE']:.4f}")
                c4.metric("Biais", f"{valeurs['biais']:.4f}")

    else:

        st.warning("Fichier de métriques introuvable.")


# --------------------------------------------------
# PREDICTION A PARTIR D'UN FICHIER CSV
# --------------------------------------------------

elif page == "Prédiction CSV":

    st.header("Prédiction NOx à partir d'un fichier CSV")

    st.write(
        """
        Importez un fichier CSV contenant les 18 variables
        FO et FG. Le modèle calculera automatiquement une
        prédiction NOx pour chaque ligne.
        """
    )

    if not FICHIER_MODELE.exists():

        st.error(
            "Modèle introuvable. Exécutez d'abord "
            "python entrainer_modele.py."
        )

    else:

        modele, colonnes = charger_modele()

        fichier = st.file_uploader(
            "Choisir un fichier CSV",
            type=["csv"]
        )

        if fichier is not None:

            try:

                df = pd.read_csv(
                    fichier,
                    sep=None,
                    engine="python"
                )

                st.subheader("Aperçu du fichier importé")
                st.dataframe(df.head(), use_container_width=True)

                # Vérifier les 18 colonnes nécessaires
                colonnes_manquantes = [
                    col for col in colonnes
                    if col not in df.columns
                ]

                if colonnes_manquantes:

                    st.error(
                        "Colonnes manquantes : "
                        + ", ".join(colonnes_manquantes)
                    )

                elif df.empty:

                    st.error("Le fichier CSV est vide.")

                else:

                    # Garder uniquement les variables du modèle
                    X_csv = df[colonnes].copy()

                    # Vérifier que les données sont numériques
                    for col in colonnes:
                        X_csv[col] = pd.to_numeric(
                            X_csv[col],
                            errors="coerce"
                        )

                    if X_csv.isna().any().any():

                        st.error(
                            "Certaines valeurs sont manquantes "
                            "ou non numériques. Corrigez le fichier CSV."
                        )

                    elif not np.isfinite(
                        X_csv.to_numpy(dtype=float)
                    ).all():

                        st.error(
                            "Le fichier contient des valeurs "
                            "infinies ou non valides."
                        )

                    else:

                        st.success(
                            f"{len(X_csv)} lignes prêtes pour la prédiction."
                        )

                        if st.button(
                            "Lancer les prédictions",
                            use_container_width=True
                        ):

                            predictions = modele.predict(X_csv)

                            resultats = df.copy()

                            resultats["NOx_predit"] = predictions

                            st.subheader("Résultats des prédictions")

                            st.dataframe(
                                resultats,
                                use_container_width=True
                            )

                            st.metric(
                                "Nombre de prédictions",
                                len(predictions)
                            )

                            st.metric(
                                "NOx moyen prédit",
                                f"{np.mean(predictions):.4f}"
                            )

                            # Préparer le fichier téléchargeable
                            csv_resultats = resultats.to_csv(
                                index=False,
                                sep=";",
                                encoding="utf-8-sig"
                            )

                            st.download_button(
                                label="Télécharger les prédictions CSV",
                                data=csv_resultats,
                                file_name="predictions_nox.csv",
                                mime="text/csv",
                                use_container_width=True
                            )

            except Exception as erreur:

                st.error(
                    f"Impossible de lire le fichier : {erreur}"
                )

# --------------------------------------------------
# VISUALISATIONS
# --------------------------------------------------

elif page == "Visualisations":

    st.header("Visualisation des résultats")

    titres = {
        "01_reel_vs_predit.png": "Valeurs réelles et prédites",
        "02_courbe_apprentissage.png": "Courbe d'apprentissage",
        "03_distribution_residus.png": "Distribution des résidus"
    }

    for fichier in FIGURES:

        chemin = DOSSIER_RESULTATS / fichier

        st.subheader(titres[fichier])

        if chemin.exists():

            st.image(
                str(chemin),
                use_container_width=True
            )

        else:

            st.warning(f"Image introuvable : {fichier}")


# --------------------------------------------------
# CRITERES D'ACCEPTATION
# --------------------------------------------------

elif page == "Critères d'acceptation":

    st.header("Vérification des critères")

    if FICHIER_CRITERES.exists():

        df = pd.read_csv(FICHIER_CRITERES, sep=";")

        st.dataframe(df, use_container_width=True)

        if "OK" in df.columns:

            succes = df["OK"].astype(str).str.lower().isin(
                ["true", "1", "oui"]
            )

            nombre_valides = int(succes.sum())
            nombre_total = len(df)

            st.metric(
                "Critères respectés",
                f"{nombre_valides}/{nombre_total}"
            )

            if nombre_valides == nombre_total:

                st.success(
                    "Tous les critères d'acceptation sont respectés."
                )

            else:

                st.warning(
                    "Certains critères ne sont pas respectés."
                )

    else:

        st.warning("Fichier de critères introuvable.")

# --------------------------------------------------
# COMPARAISON DES MODELES
# --------------------------------------------------

elif page == "Comparaison des modèles":

    st.header("Comparaison des modèles de régression")

    if FICHIER_COMPARAISON.exists():

        df = pd.read_csv(FICHIER_COMPARAISON, sep=";")

        st.subheader("Classement des modèles sur validation")

        st.caption(
            "Les modèles sont classés selon leur RMSE : "
            "plus cette valeur est faible, meilleure est la précision."
        )

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        if not df.empty and "RMSE" in df.columns:

            meilleur = df.loc[df["RMSE"].idxmin()]

            st.success(
                f"Meilleur modèle sur validation : "
                f"{meilleur['Modele']}"
            )

            c1, c2, c3 = st.columns(3)

            c1.metric("RMSE", f"{meilleur['RMSE']:.4f}")
            c2.metric("MAE", f"{meilleur['MAE']:.4f}")
            c3.metric("R", f"{meilleur['R']:.4f}")

        titres_comparaison = {
            "04_comparaison_rmse.png": "Comparaison des RMSE",
            "05_comparaison_mae.png": "Comparaison des MAE",
            "06_comparaison_r.png": "Comparaison des coefficients R"
        }

        st.divider()
        st.subheader("Graphiques comparatifs")

        for fichier in FIGURES_COMPARAISON:

            chemin = DOSSIER_RESULTATS / fichier

            st.markdown(f"**{titres_comparaison[fichier]}**")

            if chemin.exists():

                st.image(
                    str(chemin),
                    use_container_width=True
                )

            else:

                st.warning(f"Graphique introuvable : {fichier}")

    else:

        st.warning(
            "Fichier de comparaison introuvable. "
            "Exécutez d'abord python comparaison_avancee.py."
        )

# --------------------------------------------------
# INTERPRETABILITE DU MODELE
# --------------------------------------------------

elif page == "Interprétabilité du modèle":

    st.header("Interprétabilité du Soft Sensor NOx")

    st.write(
        """
        Cette analyse utilise la méthode Permutation Importance
        pour identifier les variables qui influencent le plus
        les prédictions du modèle MLP.
        """
    )

    if FICHIER_IMPORTANCE.exists():

        df_importance = pd.read_csv(
            FICHIER_IMPORTANCE,
            sep=";"
        )

        st.subheader("Classement des variables")

        st.dataframe(
            df_importance,
            use_container_width=True,
            hide_index=True
        )

        if not df_importance.empty:

            meilleure = df_importance.iloc[0]

            st.metric(
                "Variable la plus importante",
                meilleure["Variable"],
                f"{meilleure['Importance']:.4f}"
            )

        st.divider()

        st.subheader("Graphique d'importance")

        if FIGURE_IMPORTANCE.exists():

            st.image(
                str(FIGURE_IMPORTANCE),
                use_container_width=True
            )

        else:

            st.warning("Graphique introuvable.")

        st.info(
            """
            Interprétation : une importance élevée signifie que
            le mélange aléatoire de la variable provoque une
            augmentation plus importante du RMSE.

            Attention : cette méthode mesure l'importance
            prédictive, pas une relation de causalité physique.
            """
        )
        st.divider()

        st.subheader("Courbes de dépendance partielle (PDP)")

        st.write(
            """
            Ces courbes montrent comment la prédiction moyenne
            du NOx évolue lorsque les variables FG3, FO3 et FG8
            changent individuellement.
            """
        )

        if FIGURE_PDP.exists():

            st.image(
                str(FIGURE_PDP),
                use_container_width=True
            )

        else:

            st.warning(
                "Courbes PDP introuvables. "
                "Exécutez python dependance_partielle.py."
            )

        if FICHIER_PDP.exists():

            df_pdp = pd.read_csv(
                FICHIER_PDP,
                sep=";"
            )

            st.subheader("Données des courbes PDP")

            st.dataframe(
                df_pdp,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.warning("Fichier CSV des courbes PDP introuvable.")        

    else:

        st.warning(
            "Résultats introuvables. "
            "Exécutez python explainabilite.py."
        )

# --------------------------------------------------
# ROBUSTESSE DU MODELE
# --------------------------------------------------

elif page == "Robustesse du modèle":

    st.header("Analyse de robustesse du Soft Sensor NOx")

    st.write(
        """
        Cette analyse évalue la capacité du modèle MLP
        à conserver ses performances lorsque les variables
        d'entrée sont perturbées par différents niveaux de bruit.
        """
    )

    if FICHIER_ROBUSTESSE.exists():

        df_robustesse = pd.read_csv(
            FICHIER_ROBUSTESSE,
            sep=";"
        )

        st.subheader("Résultats des tests de robustesse")

        st.dataframe(
            df_robustesse,
            use_container_width=True,
            hide_index=True
        )

        if not df_robustesse.empty:

            derniere_ligne = df_robustesse.iloc[-1]

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "RMSE avec 10 % de bruit",
                f"{derniere_ligne['RMSE']:.4f}"
            )

            c2.metric(
                "MAE avec 10 % de bruit",
                f"{derniere_ligne['MAE']:.4f}"
            )

            c3.metric(
                "R avec 10 % de bruit",
                f"{derniere_ligne['R']:.4f}"
            )

        st.divider()

        st.subheader("Évolution du RMSE avec le bruit")

        if FIGURE_ROBUSTESSE.exists():

            st.image(
                str(FIGURE_ROBUSTESSE),
                use_container_width=True
            )

        else:

            st.warning("Graphique de robustesse introuvable.")

        st.info(
            """
            Interprétation :

            Lorsque le niveau de bruit augmente, le RMSE
            augmente progressivement. Le coefficient R
            reste néanmoins très élevé, ce qui montre que
            le modèle conserve une bonne capacité de prédiction
            face aux perturbations étudiées.

            Les niveaux de bruit représentent des fractions
            de l'écart-type des variables calculé sur les
            données d'entraînement.
            """
        )

    else:

        st.warning(
            "Résultats de robustesse introuvables. "
            "Exécutez python robustesse.py."
        )



# --------------------------------------------------
# SUPERVISION DU MODELE
# --------------------------------------------------

elif page == "Supervision du modèle":

    st.header("Supervision du Soft Sensor NOx")

    st.write(
        """
        Cette page permet de contrôler les données entrantes,
        de détecter les valeurs hors du domaine d'entraînement
        et de surveiller les prédictions du modèle.
        """
    )

    if not FICHIER_MODELE.exists():

        st.error("Modèle NOx introuvable.")

    elif not FICHIER_LIMITES_SUPERVISION.exists():

        st.error(
            "Fichier des limites introuvable. "
            "Exécutez python preparer_supervision.py."
        )

    else:

        modele, colonnes = charger_modele()

        limites = pd.read_csv(
            FICHIER_LIMITES_SUPERVISION,
            sep=";",
            index_col="Variable"
        )

        st.subheader("Limites du domaine d'entraînement")

        st.dataframe(
            limites,
            use_container_width=True
        )

        st.divider()

        st.subheader("Importer les données à superviser")

        st.info(
            "Importez un CSV contenant les 18 variables FO et FG. "
            "Les valeurs de NOx mesurées ne sont pas nécessaires "
            "pour effectuer le contrôle du domaine."
        )

        fichier = st.file_uploader(
            "Choisir un fichier CSV",
            type=["csv"],
            key="fichier_supervision"
        )

        if fichier is not None:

            try:

                df = pd.read_csv(
                    fichier,
                    sep=None,
                    engine="python"
                )

                st.subheader("Aperçu des données")

                st.dataframe(
                    df.head(),
                    use_container_width=True
                )

                if df.empty:

                    st.error("Le fichier CSV est vide.")

                else:

                    supervision = superviser_modele(
                        df,
                        colonnes,
                        limites
                    )

                    verification = supervision[
                        "verification_entrees"
                    ]

                    st.subheader("1. Vérification des entrées")

                    if verification["statut"] == "VALIDES":

                        st.success("Les entrées sont valides.")

                        X_csv = df[colonnes].copy()

                        for col in colonnes:
                            X_csv[col] = pd.to_numeric(
                                X_csv[col],
                                errors="coerce"
                            )

                        domaine = supervision[
                            "surveillance_domaine"
                        ]

                        st.subheader("2. Surveillance du domaine")

                        if domaine["statut"] == "DANS_DOMAINE":

                            st.success(
                                "Toutes les valeurs sont dans "
                                "les limites du domaine d'entraînement."
                            )

                        else:

                            st.warning(
                                "Certaines valeurs sont hors du domaine "
                                "d'entraînement."
                            )

                            for alerte in domaine["alertes"]:
                                st.write("- " + alerte)

                        st.subheader("3. Statut global")

                        if supervision["statut_global"] == "NORMAL":

                            st.success(
                                "Statut global : NORMAL"
                            )

                        else:

                            st.warning(
                                "Statut global : ALERTE"
                            )

                        st.subheader("4. Prédictions NOx")

                        predictions = modele.predict(X_csv)

                        resultats = df.copy()
                        resultats["NOx_predit"] = predictions

                        st.dataframe(
                            resultats,
                            use_container_width=True
                        )

                        st.metric(
                            "Nombre de prédictions",
                            len(predictions)
                        )

                        st.metric(
                            "NOx moyen prédit",
                            f"{np.mean(predictions):.4f}"
                        )

                        csv_resultats = resultats.to_csv(
                            index=False,
                            sep=";",
                            encoding="utf-8-sig"
                        )

                        st.download_button(
                            label="Télécharger les résultats",
                            data=csv_resultats,
                            file_name="supervision_nox.csv",
                            mime="text/csv"
                        )

                    else:

                        st.error(
                            "Les entrées sont invalides. "
                            "Aucune prédiction ne sera effectuée."
                        )

                        for probleme in verification["problemes"]:
                            st.write("- " + probleme)

            except Exception as erreur:

                st.error(
                    f"Erreur pendant la supervision : {erreur}"
                )

# --------------------------------------------------
# PIED DE PAGE
# --------------------------------------------------

st.divider()

st.caption(
    "Projet Soft Sensor NOx — Machine Learning et supervision industrielle"
)
