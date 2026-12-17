import pandas as pd

def prepare_city_series(df: pd.DataFrame, city: str) -> pd.DataFrame:
    city_df = df[df["city"].str.lower() == city.lower()].copy()
    if city_df.empty:
        raise ValueError(f"No observations available for city: {city}")
    city_df["date"] = pd.to_datetime(city_df["date"])
    city_df = city_df.groupby("date", as_index=False)["price_per_sqft_inr"].mean()
    return city_df.sort_values("date")

def make_supervised_features(series: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    data = series.copy().sort_values("date")
    data["year"] = data["date"].dt.year
    data["month"] = data["date"].dt.month
    data["time_index"] = range(len(data))
    for lag in (1, 3, 6, 12):
        data[f"lag_{lag}"] = data["price_per_sqft_inr"].shift(lag)
    data["rolling_3"] = data["price_per_sqft_inr"].shift(1).rolling(3).mean()
    data["rolling_12"] = data["price_per_sqft_inr"].shift(1).rolling(12).mean()
    data = data.dropna()
    features = data.drop(columns=["date", "price_per_sqft_inr"])
    target = data["price_per_sqft_inr"]
    return features, target
