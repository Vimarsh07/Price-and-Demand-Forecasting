import pandas as pd
from .config import DATA_RAW, DATA_TARIFFS

def load_data():
    sales = pd.read_csv(DATA_RAW, parse_dates=['date'])
    tariffs = pd.read_csv(DATA_TARIFFS, parse_dates=['month'])
    # forward-fill tariffs daily
    tariffs_daily = (tariffs
        .set_index('month')
        .resample('D')
        .ffill()
        .rename_axis('date')
        .reset_index()
        .rename(columns={'tariff_pct':'tariff_pct'}))
    df = sales.merge(tariffs_daily, on='date', how='left')
    df['tariff_pct'] = df['tariff_pct'].ffill().bfill()
    return df
