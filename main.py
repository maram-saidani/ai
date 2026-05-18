from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from prophet import Prophet
import pandas as pd
import numpy as np
import httpx

# ─────────────────────────────────────────────────────────────────────────────
# CRÉATION DE L'APPLICATION
# ─────────────────────────────────────────────────────────────────────────────

# On crée l'application web FastAPI
app = FastAPI()

# On autorise toutes les origines à appeler cette API (CORS ouvert)
# allow_origins=["*"]  → n'importe quel site peut appeler notre API
# allow_methods=["*"]  → toutes les méthodes HTTP sont autorisées (GET, POST…)
# allow_headers=["*"]  → tous les en-têtes HTTP sont autorisés
app.add_middleware(CORSMiddleware,
                   allow_origins=["*"],
                   allow_methods=["*"],
                   allow_headers=["*"])

# Adresse du backend Spring Boot qui contient les données des racks
SPRING_URL = "http://localhost:8086"


# ─────────────────────────────────────────────────────────────────────────────
# ROUTE PRINCIPALE : prédiction d'occupation d'un rack
# ─────────────────────────────────────────────────────────────────────────────

# Cette route est appelée via : GET /predict/5  (par exemple pour le rack n°5)
# horizon_months = nombre de mois à prédire dans le futur (6 par défaut)
@app.get("/predict/{rack_id}")
def predict(rack_id: int, horizon_months: int = 6):

    # ── 1. RÉCUPÉRATION DES DONNÉES DEPUIS LE BACKEND SPRING ─────────────────

    # On appelle l'API Spring pour récupérer la liste des événements du rack
    # Chaque événement contient : une date + un deltaU (variation d'occupation en U)
    r = httpx.get(f"{SPRING_URL}/api/occupation/events/{rack_id}")
    events = r.json()  # On convertit la réponse JSON en liste Python

    # On récupère les informations du rack (notamment sa capacité en U)
    rack = httpx.get(f"{SPRING_URL}/api/racks/{rack_id}").json()
    nombreU = rack.get("nombreU", 42)  # Si l'info est absente, on met 42U par défaut

    # Si aucun événement n'existe pour ce rack, on arrête et on retourne une erreur
    if not events:
        return {"error": "Pas de données pour ce rack"}

    # ── 2. PRÉPARATION ET NETTOYAGE DES ÉVÉNEMENTS ───────────────────────────
    #
    # NETTOYAGE 1 — Conversion des types
    # On convertit la liste d'événements en tableau pandas (comme un tableau Excel)
    df_events = pd.DataFrame(events)

    # On convertit la colonne "date" en vrai format date (avant c'était du texte)
    df_events["date"] = pd.to_datetime(df_events["date"])

    # On trie les événements du plus ancien au plus récent
    df_events = df_events.sort_values("date")

    # ── NETTOYAGE 2 — Fusion des événements du même jour ─────────────────────
    #
    # Problème : Prophet modélise une fonction date → valeur.
    # Une fonction ne peut pas retourner deux valeurs différentes pour la même date.
    # Si deux serveurs sont installés le même jour, on a deux lignes avec la même date
    # ce qui ferait planter Prophet.
    #
    # Exemple AVANT nettoyage :
    #   15/01 → +2U
    #   15/01 → +3U   ← doublon de date, Prophet plante
    #   15/01 → +1U
    #
    # Exemple APRÈS nettoyage (groupby sum) :
    #   15/01 → +6U   ← un seul événement, mathématiquement exact, Prophet est content
    #
    # Pourquoi groupby sum et pas autre chose ?
    # On additionne les deltaU du même jour car ils représentent tous des variations
    # d'occupation réelles qui se sont produites ce jour-là. La somme donne le delta
    # total exact de la journée, sans inventer de dates artificielles.
    df_events = df_events.groupby("date", as_index=False)["deltaU"].sum()

    # On calcule l'occupation cumulée au fil du temps
    # Ex : +2U, +3U, -1U  →  2, 5, 4  (cumsum = somme cumulative)
    df_events["uCumul"] = df_events["deltaU"].cumsum()

    # ── 3. CONSTRUCTION DE LA SÉRIE JOURNALIÈRE ──────────────────────────────

    # On définit la plage de dates : du premier événement à aujourd'hui
    date_min = df_events["date"].min()
    date_max = pd.Timestamp.today()

    # On crée une liste de toutes les dates jour par jour
    all_dates = pd.date_range(date_min, date_max, freq="D")

    # On crée un tableau avec une ligne par jour
    df_daily = pd.DataFrame({"ds": all_dates})

    # On fusionne ce calendrier avec les événements
    # Les jours sans événement auront des cases vides (NaN)
    df_daily = df_daily.merge(
        df_events[["date", "uCumul"]].rename(columns={"date": "ds"}),
        on="ds", how="left"
    )

    # ── NETTOYAGE 3 — Remplissage des jours sans événement ───────────────────
    #
    # Problème : on n'a des événements que quand quelque chose change dans le rack.
    # Les jours sans installation ni retrait de serveur n'ont aucune ligne → NaN.
    # Prophet a besoin d'une valeur pour chaque point de la série.
    #
    # Exemple AVANT :
    #   01/01 → 40%
    #   02/01 → NaN   ← aucun événement ce jour
    #   03/01 → NaN   ← aucun événement ce jour
    #   04/01 → 55%   ← nouveau serveur installé
    #
    # Exemple APRÈS (ffill = forward fill) :
    #   01/01 → 40%
    #   02/01 → 40%   ← on répète la dernière valeur connue
    #   03/01 → 40%   ← on répète la dernière valeur connue
    #   04/01 → 55%
    #
    # fillna(0) : les jours avant le tout premier événement valent 0
    # (le rack était vide au départ)
    df_daily["uCumul"] = df_daily["uCumul"].ffill().fillna(0)

    # ── NETTOYAGE 4 — Calcul du taux et blocage entre 0% et 100% ─────────────
    #
    # Problème : Prophet peut prédire des valeurs absurdes comme 110% ou -5%
    # car il ne connaît pas la contrainte physique du rack.
    #
    # .clip(0, 100) bloque le taux entre 0% (rack vide) et 100% (rack plein)
    # .round(1)     arrondit à 1 décimale pour alléger les données
    df_daily["y"] = (df_daily["uCumul"] / nombreU * 100).clip(0, 100).round(1)

    # ── 4. AGRÉGATION PAR MOIS ───────────────────────────────────────────────

    # On regroupe par mois et on garde la dernière valeur de chaque mois
    # Résultat : au lieu de milliers de lignes (jours), on a quelques dizaines (mois)
    df_monthly = df_daily.groupby(df_daily["ds"].dt.to_period("M")).agg(
        ds=("ds", "last"),   # On prend la dernière date du mois
        y=("y",  "last")     # On prend le taux à la fin du mois
    ).reset_index(drop=True)

    # ── 5. DÉTECTION D'UNE SÉRIE PLATE (données insuffisantes) ───────────────

    # On compte combien de valeurs différentes existent dans nos données
    valeurs_uniques = df_monthly["y"].nunique()

    # On récupère le taux d'occupation du dernier mois (= taux actuel)
    # iloc[-1] = dernière ligne du tableau
    taux_actuel = round(float(df_monthly["y"].iloc[-1]), 1)

    # ── NETTOYAGE 5 — Détection d'une série trop plate pour Prophet ──────────
    #
    # Problème : si un rack n'a quasiment pas bougé depuis sa création,
    # la série ressemble à :  0%, 0%, 0%, 40%, 40%, 40%
    # Prophet n'a aucune tendance à analyser et va inventer une prédiction
    # aléatoire et non fiable.
    #
    # On détecte ce cas quand il y a ≤ 2 valeurs uniques dans l'historique mensuel.
    # Dans ce cas on ne lance pas Prophet — on retourne simplement le taux actuel
    # comme prédiction, avec un avertissement clair pour le frontend.
    if valeurs_uniques <= 2:

        # On formate l'historique réel en liste de dictionnaires
        historique = [
            {
                "date": row["ds"].strftime("%Y-%m"),  # Format "2024-01"
                "taux": round(float(row["y"]), 1),
                "isPrediction": False                  # C'est une vraie donnée
            }
            for _, row in df_monthly.iterrows()
        ]

        # On calcule les prochains mois à prédire
        last_month = df_monthly["ds"].iloc[-1]
        future_months = pd.date_range(
            last_month + pd.DateOffset(months=1),  # On commence au mois suivant
            periods=horizon_months,
            freq="MS"  # "MS" = début de chaque mois
        )

        # Pour chaque mois futur, on répète simplement le taux actuel
        prediction = [
            {
                "date": d.strftime("%Y-%m"),
                "taux": taux_actuel,
                "isPrediction": True  # C'est une prédiction (basique)
            }
            for d in future_months
        ]

        # On retourne le résultat avec un avertissement
        return {
            "rackId":        rack_id,
            "nombreU":       nombreU,
            "data":          historique + prediction,  # Historique + prédiction
            "tauxActuel":    taux_actuel,
            "tauxPreditJ30": taux_actuel,
            "avertissement": "Données insuffisantes pour une prédiction (série constante)"
        }

    # ── 6. PRÉDICTION AVEC PROPHET (cas normal) ───────────────────────────────

    # On configure le modèle Prophet
    model = Prophet(
        weekly_seasonality=False,     # Pas besoin d'analyser par jour de semaine (données mensuelles)
        yearly_seasonality=False,     # On cherche des tendances annuelles (saisonnalité)
        changepoint_prior_scale=0.05  # Faible valeur = Prophet suit doucement les changements
                                      # (moins sensible aux pics ou anomalies)
                                      # Prophet est prudent, il ne change pas de tendance pour un simple pic
    )

    # On entraîne Prophet sur nos données historiques mensuelles
    # Il apprend la tendance et la saisonnalité à partir des colonnes "ds" (date) et "y" (taux)
    model.fit(df_monthly[["ds", "y"]])

    # On crée un tableau avec les dates futures à prédire
    future = model.make_future_dataframe(periods=horizon_months, freq="MS")

    # Prophet calcule ses prédictions pour toutes les dates (passées + futures)
    forecast = model.predict(future)

    # On formate l'historique réel (mêmes données qu'avant, sans Prophet)
    historique = [
        {
            "date": row["ds"].strftime("%Y-%m"),
            "taux": round(float(row["y"]), 1),
            "isPrediction": False
        }
        for _, row in df_monthly.iterrows()
    ]

    # On formate les prédictions futures
    # forecast.tail(horizon_months) = on prend uniquement les dernières lignes = les mois futurs
    # "yhat" = nom que Prophet donne à sa valeur prédite
    # np.clip(yhat, 0, 100) = on bloque entre 0% et 100% (même nettoyage que pour l'historique)
    prediction = [
        {
            "date": row["ds"].strftime("%Y-%m"),
            "taux": round(float(np.clip(row["yhat"], 0, 100)), 1),
            "isPrediction": True
        }
        for _, row in forecast.tail(horizon_months).iterrows()
    ]

    # On retourne le résultat final
    return {
        "rackId":        rack_id,
        "nombreU":       nombreU,
        "data":          historique + prediction,       # Toutes les données (réelles + prédites)
        "tauxActuel":    historique[-1]["taux"],        # Taux du dernier mois réel
        "tauxPreditJ30": prediction[-1]["taux"]         # Taux prédit au dernier mois de l'horizon
    }


# ─────────────────────────────────────────────────────────────────────────────
# ROUTE DE VÉRIFICATION
# ─────────────────────────────────────────────────────────────────────────────

# Route simple pour vérifier que le service fonctionne
# Appelée via : GET /health
@app.get("/health")
def health():
    return {"status": "ok"}