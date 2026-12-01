"""ProphetEstate backend: serves the website + ML valuation API (FastAPI)."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
MODEL = joblib.load(ROOT / "artifacts" / "model.joblib")
META = json.loads((ROOT / "artifacts" / "metadata.json").read_text())
Q = META["conformal_half_width"]  # 90% split-conformal half-width (USD, dataset scale)

# City -> coordinates + ocean proximity (matches the cities in the frontend dropdown)
# plus the frontend's market benchmarks (median price, 5-yr growth %).
CITIES = {
    "Chula Vista":   dict(lat=32.6401, lon=-117.0842, prox="<1H OCEAN", median=820000,  growth=5.1),
    "San Diego":     dict(lat=32.7157, lon=-117.1611, prox="NEAR OCEAN", median=920000,  growth=5.2),
    "Beverly Hills": dict(lat=34.0736, lon=-118.4004, prox="<1H OCEAN", median=3200000, growth=6.4),
    "Malibu":        dict(lat=34.0259, lon=-118.7798, prox="NEAR OCEAN", median=3100000, growth=5.8),
    "Irvine":        dict(lat=33.6846, lon=-117.8265, prox="<1H OCEAN", median=1280000, growth=5.5),
    "Palo Alto":     dict(lat=37.4419, lon=-122.1430, prox="NEAR BAY",   median=2400000, growth=4.9),
    "Los Angeles":   dict(lat=34.0522, lon=-118.2437, prox="<1H OCEAN", median=720000,  growth=5.8),
    "Sacramento":    dict(lat=38.5816, lon=-121.4944, prox="INLAND",     median=480000,  growth=6.8),
}
COND = {"Luxury": 1.15, "Renovated": 1.08, "Good": 1.0, "Fair": 0.92}
SQFT_PER_ROOM = 330.0   # assumption: converts floor area to the dataset's "rooms per household"

# Neighbourhood context (income, age, density) = median of the 40 nearest census districts.
_df = pd.read_csv(ROOT / "data" / "housing.csv")
for c in CITIES.values():
    d = (_df.latitude - c["lat"]) ** 2 + (_df.longitude - c["lon"]) ** 2
    near = _df.loc[d.nsmallest(40).index]
    c["income"] = float(near.median_income.median())
    c["age"] = float(near.housing_median_age.median())
    c["pop_hh"] = float((near.population / near.households).median())


def _raw_predict(city: dict, sqft: float, bhk: float) -> float:
    rooms = max(bhk + 1.0, sqft / SQFT_PER_ROOM)
    row = pd.DataFrame([{
        "latitude": city["lat"], "longitude": city["lon"], "median_income": city["income"],
        "housing_median_age": city["age"], "rooms_per_household": rooms,
        "bedrooms_per_household": bhk, "population_per_household": city["pop_hh"],
        "ocean_proximity": city["prox"]}])
    return float(np.expm1(MODEL.predict(row))[0])


# Market calibration: the training data is a 1990 census, so raw outputs are in 1990-era dollars.
# Scale each city so that a typical home (2,000 sqft, 3 bed) lands on that city's current market median.
for c in CITIES.values():
    c["scale"] = c["median"] / _raw_predict(c, 2000, 3)

app = FastAPI(title="ProphetEstate API", version="2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class PredictIn(BaseModel):
    city: str
    sqft: float = Field(..., ge=300, le=20000)
    bhk: float = Field(3, ge=1, le=10)
    condition: str = "Good"


@app.post("/api/predict")
def predict(p: PredictIn):
    city = CITIES.get(p.city) or CITIES["Los Angeles"]
    raw = _raw_predict(city, 2000, 3)            # ML model: location/neighbourhood-level value
    # Size layer (assumption, NOT learned: the dataset has no sqft column): price scales ~sqft^0.7, +3%/bedroom
    size = (p.sqft / 2000.0) ** 0.7 * (1 + 0.03 * (p.bhk - 3))
    m = city["scale"] * COND.get(p.condition, 1.0) * size
    fair = max(round(raw * m, -3), 50000)
    half = Q * m                                                 # conformal half-width, rescaled
    low, high = max(round(fair - half, -3), 0), round(fair + half, -3)
    roi5 = ((1 + city["growth"] / 100) ** 5 - 1) * 100
    return {
        "estimated_price": int(fair),
        "confidence_interval": {"low": int(low), "high": int(high), "level": 0.90,
                                "method": "split conformal"},
        "neighborhood_benchmark": {"city": p.city, "median_price": city["median"],
                                   "five_year_roi": f"+{roi5:.1f}%"},
        "formatted_inr": "₹" + f"{int(fair * 83):,}",
        "model": {"name": META["selected_model"], "test_r2": META["test"]["r2"],
                  "test_mae": META["test"]["mae"]},
    }


class ROIIn(BaseModel):
    purchase_price: float = Field(..., gt=0)
    holding_period_years: float = Field(..., gt=0)
    expected_resale_value: float = Field(..., ge=0)
    acquisition_costs: float = 0
    renovation_costs: float = 0
    monthly_rent: float = 0
    vacancy_rate_pct: float = Field(0, ge=0, le=100)
    annual_operating_expenses: float = 0
    selling_costs: float = 0


@app.post("/api/roi")
def roi(r: ROIIn):
    """ROI(%) = (net resale + cumulative net rent - initial investment) / initial investment x 100"""
    initial = r.purchase_price + r.acquisition_costs + r.renovation_costs
    gross = r.monthly_rent * 12 * r.holding_period_years
    net_rent = gross - gross * r.vacancy_rate_pct / 100 - r.annual_operating_expenses * r.holding_period_years
    net_resale = r.expected_resale_value - r.selling_costs
    profit = net_resale + net_rent - initial
    return {"initial_investment": round(initial, 2), "cumulative_net_rental_income": round(net_rent, 2),
            "net_resale_proceeds": round(net_resale, 2), "net_profit": round(profit, 2),
            "roi_pct": round(profit / initial * 100, 2)}


@app.get("/api/health")
def health():
    return {"status": "ok", **META["test"], "model": META["selected_model"]}


# Stubs so the frontend's save/delete/tour calls don't 404 (it stores listings in localStorage).
@app.post("/api/properties")
def _props_post(body: dict = None):
    return {"status": "ok"}


@app.delete("/api/properties/{pid}")
def _props_del(pid: str):
    return {"status": "ok"}


@app.post("/api/tours/offline")
def _tours(body: dict = None):
    return {"status": "ok"}


@app.get("/")
def index():
    return FileResponse(ROOT / "frontend" / "index.html")
