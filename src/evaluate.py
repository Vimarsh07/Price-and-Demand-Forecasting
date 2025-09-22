import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error

from .config import MODEL_PATH, RESULTS_PATH
from .data_prep import load_data
from .features import make_features, pd

FEATURES = [
    'sku_ix','price','promo','tariff_pct','tariff_roll180','tariff_delta7',
    'units_lag_7','units_lag_14','price_lag_7','price_lag_14',
    'units_roll7','price_roll7','dow','month'
]

def main():
    df = load_data()
    df_feat = make_features(df)
    model = joblib.load(MODEL_PATH)

    X = df_feat[FEATURES].values
    y = df_feat['units'].values
    preds = model.predict(X)

    mae = float(mean_absolute_error(y, preds))
    mape = float(mean_absolute_percentage_error(y, preds))

    # Simple per-approach eval table mock (Baseline vs Model)
    baseline = df_feat.groupby('sku')['units'].shift(7).fillna(df_feat['units'].mean())
    mae_base = float(mean_absolute_error(y, baseline))
    mape_base = float(mean_absolute_percentage_error(y, baseline))

    table = pd.DataFrame({
        "Approach": ["Baseline (Naive lag-7)", "XGBoost (tariff-aware)"],
        "MAE": [round(mae_base,2), round(mae,2)],
        "MAPE": [round(mape_base,4), round(mape,4)]
    })
    print(table.to_string(index=False))
    with open(RESULTS_PATH, 'w') as f:
        json.dump({"baseline": {"mae":mae_base,"mape":mape_base}, "model":{"mae":mae,"mape":mape}}, f, indent=2)

if __name__ == "__main__":
    main()
