from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import joblib
from datetime import datetime, timedelta

# =========================
# APP
# =========================
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# LOAD MODEL + DATA
# =========================
model = joblib.load("passenger_model.pkl")
trips_df = pd.read_csv("morocco_voyages_2025.csv")


# =========================
# HELPERS
# =========================
fr_days = {
    "Monday": "lundi",
    "Tuesday": "mardi",
    "Wednesday": "mercredi",
    "Thursday": "jeudi",
    "Friday": "vendredi",
    "Saturday": "samedi",
    "Sunday": "dimanche"
}


def get_season(d):
    m = d.month
    if m in [12, 1, 2]:
        return "hiver"
    elif m in [3, 4, 5]:
        return "printemps"
    elif m in [6, 7, 8]:
        return "ete"
    return "automne"


def get_special_period(d):
    if d.month in [7, 8]:
        return "vacances_ete"
    return "normale"


def prepare_payload(df):
    df = df.copy()

    df["heure_depart"] = (
        df["heure_depart"]
        .astype(str)
        .str.split(":")
        .str[0]
        .astype(int)
    )

    return df


def forecast_route_generic(ville_depart, ville_arrivee, days):
    templates = trips_df[
        (trips_df["ville_depart"] == ville_depart) &
        (trips_df["ville_arrivee"] == ville_arrivee)
    ][["heure_depart", "compagnie_id", "capacite_car"]].drop_duplicates()

    if templates.empty:
        return {"error": "route not found"}

    rows = []
    dates = []

    for i in range(days):
        d = datetime.today() + timedelta(days=i)

        for _, trip in templates.iterrows():
            rows.append({
                "ville_depart": ville_depart,
                "ville_arrivee": ville_arrivee,
                "heure_depart": trip["heure_depart"],
                "jour_semaine": fr_days[d.strftime("%A")],
                "mois": d.month,
                "saison": get_season(d),
                "est_weekend": int(d.weekday() >= 5),
                "periode_speciale": get_special_period(d),
                "compagnie_id": trip["compagnie_id"],
                "capacite_car": trip["capacite_car"]
            })

            dates.append(d.strftime("%Y-%m-%d"))

    df = pd.DataFrame(rows)
    X = prepare_payload(df)
    preds = model.predict(X)

    result_df = pd.DataFrame({
        "date": dates,
        "pred": preds
    })

    final = (
        result_df
        .groupby("date")["pred"]
        .sum()
        .reset_index()
    )

    return final.to_dict(orient="records")


# =========================
# ROUTE FORECASTS
# =========================
@app.get("/forecast/route/nextweek")
def forecast_route_nextweek(
    ville_depart: str,
    ville_arrivee: str
):
    return forecast_route_generic(
        ville_depart,
        ville_arrivee,
        7
    )


@app.get("/forecast/route/nextmonth")
def forecast_route_nextmonth(
    ville_depart: str,
    ville_arrivee: str
):
    return forecast_route_generic(
        ville_depart,
        ville_arrivee,
        30
    )


# =========================
# TOP ROUTES
# =========================
@app.get("/forecast/top-routes")
def forecast_top_routes(days: int = 7):

    routes = (
        trips_df[["ville_depart", "ville_arrivee"]]
        .drop_duplicates()
        .values.tolist()
    )

    results = []

    for dep, arr in routes:
        preds = forecast_route_generic(dep, arr, days)

        total = sum(x["pred"] for x in preds)

        results.append({
            "route": f"{dep} - {arr}",
            "pred": round(total)
        })

    return sorted(
        results,
        key=lambda x: x["pred"],
        reverse=True
    )


# =========================
# ROUTE BY COMPANY
# =========================
@app.get("/forecast/route/by-company")
def forecast_route_by_company(
    ville_depart: str,
    ville_arrivee: str,
    days: int = 7
):

    templates = trips_df[
        (trips_df["ville_depart"] == ville_depart) &
        (trips_df["ville_arrivee"] == ville_arrivee)
    ]

    rows = []
    companies = []

    for i in range(days):
        d = datetime.today() + timedelta(days=i)

        for _, trip in templates.iterrows():
            rows.append({
                "ville_depart": ville_depart,
                "ville_arrivee": ville_arrivee,
                "heure_depart": trip["heure_depart"],
                "jour_semaine": fr_days[d.strftime("%A")],
                "mois": d.month,
                "saison": get_season(d),
                "est_weekend": int(d.weekday() >= 5),
                "periode_speciale": get_special_period(d),
                "compagnie_id": trip["compagnie_id"],
                "capacite_car": trip["capacite_car"]
            })

            companies.append(trip["compagnie_id"])

    df = pd.DataFrame(rows)
    preds = model.predict(prepare_payload(df))

    result = pd.DataFrame({
        "company": companies,
        "pred": preds
    })

    return (
        result.groupby("company")["pred"]
        .sum()
        .reset_index()
        .sort_values("pred", ascending=False)
        .to_dict(orient="records")
    )


# =========================
# COMPANY LOAD
# =========================
@app.get("/forecast/company-load")
def forecast_company_load(days: int = 30):

    rows = []
    companies = []

    for i in range(days):
        d = datetime.today() + timedelta(days=i)

        for _, trip in trips_df.iterrows():
            rows.append({
                "ville_depart": trip["ville_depart"],
                "ville_arrivee": trip["ville_arrivee"],
                "heure_depart": trip["heure_depart"],
                "jour_semaine": fr_days[d.strftime("%A")],
                "mois": d.month,
                "saison": get_season(d),
                "est_weekend": int(d.weekday() >= 5),
                "periode_speciale": get_special_period(d),
                "compagnie_id": trip["compagnie_id"],
                "capacite_car": trip["capacite_car"]
            })

            companies.append(trip["compagnie_id"])

    df = pd.DataFrame(rows)
    preds = model.predict(prepare_payload(df))

    result = pd.DataFrame({
        "company": companies,
        "pred": preds
    })

    return (
        result.groupby("company")["pred"]
        .sum()
        .reset_index()
        .sort_values("pred", ascending=False)
        .to_dict(orient="records")
    )


# =========================
# LIST ROUTES
# =========================
@app.get("/routes/list")
def list_routes():
    return (
        trips_df[["ville_depart", "ville_arrivee"]]
        .drop_duplicates()
        .sort_values(["ville_depart", "ville_arrivee"])
        .to_dict(orient="records")
    )


# =========================
# LIST COMPANIES
# =========================
@app.get("/companies/list")
def list_companies():
    return (
        trips_df["compagnie_id"]
        .drop_duplicates()
        .sort_values()
        .tolist()
    )