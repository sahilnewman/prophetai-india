from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from prophet import Prophet
from app.core.config import settings
from .features import prepare_city_series, make_supervised_features

DATA_NOTICE = ("Demonstration estimate based on synthetic sample data. Not a property valuation, "
               "market quote, guarantee, or financial advice.")

class ForecastService:
    def __init__(self):
        self.data_path = Path(settings.data_path)
        self.model_dir = Path(settings.model_dir)
        self._df = None

    @property
    def df(self):
        if self._df is None:
            self._df = pd.read_csv(self.data_path)
        return self._df

    def predict(self, req):
        city = req.city
        series = prepare_city_series(self.df, city)
        key = city.lower().replace(" ", "_")
        prophet_path = self.model_dir / f"{key}_prophet.joblib"
        xgb_path = self.model_dir / f"{key}_xgb.joblib"
        features_path = self.model_dir / f"{key}_features.joblib"
        prophet_pred = None
        lower = upper = None
        if prophet_path.exists():
            prophet = joblib.load(prophet_path)
            future = prophet.make_future_dataframe(periods=max(0, (req.target_year - series.date.max().year) * 12), freq="MS")
            forecast = prophet.predict(future)
            target_rows = forecast[forecast["ds"].dt.year == req.target_year]
            if target_rows.empty:
                target_rows = forecast.tail(12)
            prophet_pred = float(target_rows["yhat"].mean())
            lower = float(target_rows["yhat_lower"].mean())
            upper = float(target_rows["yhat_upper"].mean())

        xgb_pred = None
        if xgb_path.exists() and features_path.exists():
            model = joblib.load(xgb_path)
            feature_names = joblib.load(features_path)
            hist = series.copy()
            # Recursive monthly forecasts: each predicted month feeds subsequent lags.
            while hist["date"].max().year < req.target_year or (
                hist["date"].max().year == req.target_year and hist["date"].max().month < 12
            ):
                next_date = hist["date"].max() + pd.offsets.MonthBegin(1)
                vals = hist["price_per_sqft_inr"].tolist()
                row = {
                    "year": next_date.year, "month": next_date.month, "time_index": len(hist),
                    "lag_1": vals[-1], "lag_3": vals[-3], "lag_6": vals[-6], "lag_12": vals[-12],
                    "rolling_3": float(np.mean(vals[-3:])), "rolling_12": float(np.mean(vals[-12:]))
                }
                pred = float(model.predict(pd.DataFrame([[row[c] for c in feature_names]], columns=feature_names))[0])
                hist.loc[len(hist)] = [next_date, max(1, pred)]
            xgb_pred = float(hist[hist.date.dt.year == req.target_year]["price_per_sqft_inr"].mean())

        if prophet_pred is None and xgb_pred is None:
            raise RuntimeError("Models not trained. Run python scripts/train.py first.")
        if req.model == "prophet":
            value = prophet_pred if prophet_pred is not None else xgb_pred
        elif req.model == "xgboost":
            value = xgb_pred if xgb_pred is not None else prophet_pred
        else:
            values = [v for v in (prophet_pred, xgb_pred) if v is not None]
            value = float(np.mean(values))

        value = max(1.0, float(value))
        total = value * req.area_sqft
        return {
            "city": city, "target_year": req.target_year, "bhk": req.bhk,
            "area_sqft": req.area_sqft,
            "predicted_price_per_sqft_inr": round(value, 2),
            "estimated_total_price_inr": round(total, 2),
            "model": req.model,
            "lower_total_price_inr": round(max(1, lower) * req.area_sqft, 2) if lower is not None else None,
            "upper_total_price_inr": round(max(1, upper) * req.area_sqft, 2) if upper is not None else None,
            "interval_source": "Prophet 80% model interval; not calibrated" if lower is not None else None,
            "data_notice": DATA_NOTICE,
            "assumptions": [
                "City-level average used; locality premium/discount is not modelled.",
                "BHK and property type are captured as request context but do not alter the city-level per-sq-ft model.",
                "Area multiplies the per-square-foot estimate; taxes, registration, parking and furnishing are excluded.",
                "Long-horizon extrapolation is highly uncertain."
            ]
        }
