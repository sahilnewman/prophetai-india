from pathlib import Path
import numpy as np
import pandas as pd

CITIES = {
    "Mumbai": 18500, "Pune": 7800, "Hyderabad": 8500, "Chennai": 7600,
    "Bangalore": 9200, "Delhi NCR": 11000, "Gurgaon": 12500, "Noida": 8500,
    "Chandigarh": 9000, "Nagpur": 4800, "Kolkata": 6200, "Ahmedabad": 5600, "Jaipur": 5200
}

def main():
    rng = np.random.default_rng(42)
    dates = pd.date_range("2016-01-01", "2025-12-01", freq="MS")
    rows = []
    for city, base in CITIES.items():
        city_factor = rng.normal(1.0, 0.035)
        annual_growth = rng.uniform(0.035, 0.075)
        for i, dt in enumerate(dates):
            trend = (1 + annual_growth) ** (i / 12)
            cycle = 1 + 0.018 * np.sin(2 * np.pi * dt.month / 12)
            noise = rng.normal(1, 0.018)
            price = base * city_factor * trend * cycle * noise
            rows.append({"date": dt.strftime("%Y-%m-%d"), "city": city,
                         "price_per_sqft_inr": round(float(price), 2),
                         "source": "synthetic_demo"})
    out = Path("data/sample_property_prices.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Wrote {len(rows)} synthetic rows to {out}")

if __name__ == "__main__":
    main()
