from fastapi import FastAPI
from pydantic import BaseModel
import joblib, json
import pandas as pd
from pathlib import Path
from datetime import datetime

from ..src.config import MODEL_PATH, ELASTICITY_PATH
from ..src.data_prep import load_data
from ..src.features import make_features

app = FastAPI(title="Specialty Importer Forecasting API")

FEATURES = [
    'sku_ix','price','promo','tariff_pct','tariff_roll180','tariff_delta7',
    'units_lag_7','units_lag_14','price_lag_7','price_lag_14',
    'units_roll7','price_roll7','dow','month'
]

# Lazy load
_model = None
_elasticity = None
_data = None
_feat = None

class ForecastReq(BaseModel):
    sku: str
    price: float
    tariff_delta_pct: float = 0.0
    promo: int = 0

@app.get("/health")
def health():
    return {"status": "ok"}

def ensure_loaded():
    global _model, _elasticity, _data, _feat
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    if _elasticity is None:
        with open(ELASTICITY_PATH) as f:
            _elasticity = json.load(f)
    if _data is None or _feat is None:
        _data = load_data()
        _feat = make_features(_data)

@app.post("/forecast")
def forecast(req: ForecastReq):
    ensure_loaded()
    # Use most recent row for the SKU as base features, then modify price/tariff
    df_sku = _feat[_feat['sku'] == req.sku].copy()
    if df_sku.empty:
        return {"error": f"Unknown SKU: {req.sku}"}
    latest = df_sku.sort_values('date').iloc[-1:].copy()
    latest.loc[:, 'price'] = req.price
    latest.loc[:, 'promo'] = req.promo
    # Apply tariff what-if
    latest.loc[:, 'tariff_pct'] = latest['tariff_pct'] * (1.0 + req.tariff_delta_pct/100.0)
    # Recompute derived tariff features approximately (kept simple in demo)
    latest.loc[:, 'tariff_delta7'] = latest['tariff_delta7']
    pred_units = float(_model.predict(latest[FEATURES].values)[0])

    # Simple suggested price using elasticity
    e = float(_elasticity.get(req.sku, -0.5))
    suggested_price = round(req.price * (1 - 0.01*e), 2)

    return {
        "sku": req.sku,
        "pred_units": pred_units,
        "suggested_price": suggested_price,
        "elasticity": e
    }
