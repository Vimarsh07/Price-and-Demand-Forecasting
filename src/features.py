import pandas as pd
import numpy as np

def make_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(['sku','date']).copy()
    # Lags
    for lag in [1,7,14]:
        df[f'units_lag_{lag}'] = df.groupby('sku')['units'].shift(lag)
        df[f'price_lag_{lag}'] = df.groupby('sku')['price'].shift(lag)
    # Rolling means
    df['units_roll7'] = df.groupby('sku')['units'].transform(lambda s: s.rolling(7, min_periods=1).mean())
    df['price_roll7'] = df.groupby('sku')['price'].transform(lambda s: s.rolling(7, min_periods=1).mean())
    # Tariff deltas (last 6 months proxy: 180d rolling)
    df['tariff_roll180'] = df['tariff_pct'].rolling(180, min_periods=1).mean()
    df['tariff_delta7'] = df['tariff_pct'] - df['tariff_pct'].shift(7)
    # Calendar
    df['dow'] = df['date'].dt.dayofweek
    df['month'] = df['date'].dt.month
    # Encode SKU simple (label encoding)
    sku_map = {sku:i for i,sku in enumerate(sorted(df['sku'].unique()))}
    df['sku_ix'] = df['sku'].map(sku_map).astype(int)
    # Drop early NA rows from lags
    df = df.dropna(subset=['units_lag_7','price_lag_7']).reset_index(drop=True)
    return df
