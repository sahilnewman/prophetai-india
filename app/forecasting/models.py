from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from prophet import Prophet
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from .features import prepare_city_series, make_supervised_features

def train_city_models(df: pd.DataFrame, city: str, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    series = prepare_city_series(df, city)
    if len(series) < 30:
        raise ValueError(f"At least 30 monthly rows required for {city}; got {len(series)}")

    split = max(24, int(len(series) * 0.8))
    train_series, test_series = series.iloc[:split], series.iloc[split:]
    if test_series.empty:
        raise ValueError("Not enough observations for chronological validation")

    prophet = Prophet(yearly_seasonality=True, weekly_seasonality=False,
                      daily_seasonality=False, interval_width=0.80)
    prophet.fit(train_series.rename(columns={"date": "ds", "price_per_sqft_inr": "y"}))
    p_future = prophet.predict(test_series[["date"]].rename(columns={"date": "ds"}))
    p_pred = p_future["yhat"].clip(lower=1).to_numpy()

    X, y = make_supervised_features(series)
    # Keep chronological order; test feature rows are aligned to the last test timestamps.
    train_end_date = train_series["date"].max()
    train_mask = pd.to_datetime(series.loc[X.index if X.index.isin(series.index).all() else [], "date"]) if False else None
    X_all = X.copy()
    y_all = y.copy()
    dates = series.loc[X.index, "date"]
    x_train, x_test = X_all[dates <= train_end_date], X_all[dates > train_end_date]
    y_train, y_test = y_all.loc[x_train.index], y_all.loc[x_test.index]
    if len(x_test) == 0:
        x_train, x_test = X_all.iloc[:-max(1, len(test_series))], X_all.iloc[-max(1, len(test_series)):]
        y_train, y_test = y_all.loc[x_train.index], y_all.loc[x_test.index]

    xgb = XGBRegressor(n_estimators=350, max_depth=3, learning_rate=0.035,
                       subsample=0.9, colsample_bytree=0.9, objective="reg:squarederror",
                       random_state=42)
    xgb.fit(x_train, y_train)
    x_pred = np.maximum(1, xgb.predict(x_test))
    actual = y_test.to_numpy()
    metrics = {
        "prophet_mae": float(mean_absolute_error(test_series["price_per_sqft_inr"].iloc[-len(p_pred):], p_pred[-len(test_series):])),
        "xgboost_mae": float(mean_absolute_error(actual, x_pred)),
        "xgboost_rmse": float(np.sqrt(mean_squared_error(actual, x_pred))),
    }
    prophet.fit(series.rename(columns={"date": "ds", "price_per_sqft_inr": "y"}))
    xgb.fit(X, y)
    joblib.dump(prophet, output_dir / f"{city.lower().replace(' ', '_')}_prophet.joblib")
    joblib.dump(xgb, output_dir / f"{city.lower().replace(' ', '_')}_xgb.joblib")
    joblib.dump(list(X.columns), output_dir / f"{city.lower().replace(' ', '_')}_features.joblib")
    return metrics

def load_model(path: Path):
    return joblib.load(path)
