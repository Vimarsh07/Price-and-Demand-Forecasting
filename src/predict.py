import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from .config import MODEL_PATH, ELASTICITY_PATH
from .data_prep import load_data
from .features import make_features

FEATURES = [
    'sku_ix','price','promo','tariff_pct','tariff_roll180','tariff_delta7',
    'units_lag_7','units_lag_14','price_lag_7','price_lag_14',
    'units_roll7','price_roll7','dow','month'
]

def batch_predict():
    df = load_data()
    df_feat = make_features(df)
    model = joblib.load(MODEL_PATH)
    preds = model.predict(df_feat[FEATURES])
    df_out = df_feat[['date','sku','price','tariff_pct']].copy()
    df_out['pred_units'] = preds
    return df_out

if __name__ == "__main__":
    out = batch_predict()
    print(out.tail().to_string(index=False))
