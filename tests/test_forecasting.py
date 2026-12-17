import pandas as pd
from app.core.config import SUPPORTED_CITIES
from app.forecasting.features import prepare_city_series, make_supervised_features

def test_all_cities_present():
    df = pd.read_csv("data/sample_property_prices.csv")
    assert set(SUPPORTED_CITIES).issubset(set(df.city.unique()))

def test_features_have_lags():
    df = pd.read_csv("data/sample_property_prices.csv")
    series = prepare_city_series(df, "Hyderabad")
    X, y = make_supervised_features(series)
    assert "lag_12" in X.columns
    assert len(X) == len(y)
    assert len(X) > 20
