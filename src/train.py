import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from .config import MODEL_PATH, ELASTICITY_PATH, RESULTS_PATH
from .data_prep import load_data
from .features import make_features

FEATURES = [
    'sku_ix','price','promo','tariff_pct','tariff_roll180','tariff_delta7',
    'units_lag_7','units_lag_14','price_lag_7','price_lag_14',
    'units_roll7','price_roll7','dow','month'
]

def estimate_elasticity(df: pd.DataFrame) -> dict:
    # Simple log-log regression per SKU: log(units) ~ log(price)
    elastic = {}
    for sku, g in df.groupby('sku'):
        g = g[(g['units']>0) & (g['price']>0)].copy()
        if len(g) < 20:
            elastic[sku] = -0.5  # default
            continue
        x = np.log(g['price'].values)
        y = np.log(g['units'].values)
        # OLS slope
        slope = np.cov(x, y, ddof=0)[0,1] / np.var(x, ddof=0)
        elastic[sku] = slope  # usually negative
    return elastic

def main():
    df = load_data()
    df_feat = make_features(df)
    X = df_feat[FEATURES].values
    y = df_feat['units'].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True)

    model = XGBRegressor(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
        n_jobs=4,
        objective='reg:squarederror'
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = float(mean_absolute_error(y_test, preds))
    mape = float(mean_absolute_percentage_error(y_test, preds))

    # Save model
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    # Elasticity
    elasticity = estimate_elasticity(df_feat)
    with open(ELASTICITY_PATH, 'w') as f:
        json.dump(elasticity, f, indent=2)

    results = {
        "mae": mae,
        "mape": mape,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test))
    }
    with open(RESULTS_PATH, 'w') as f:
        json.dump(results, f, indent=2)

    print("Saved model to:", MODEL_PATH)
    print("Eval:", results)

if __name__ == "__main__":
    main()
