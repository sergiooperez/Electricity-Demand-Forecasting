"""
ECON 5371: Time-Series Forecasting
Author: Sergio O. Perez
University of Texas at El Paso

Purpose:
    Estimate a weather-adjusted SARIMAX model for
    monthly U.S. commercial electricity sales.

Input:
    data/clean/electricity_sales_weather_2010_2025.csv

Outputs:
    Weather-adjusted electricity forecasts,
    model estimation results, and forecast figures.

Output directory:
    output/trend_stationarity_results/

Estimation period:
    January 2010 through December 2021.

Evaluation period:
    January 2022 through December 2025.

Note:
    Forecasts are conditional on observed heating
    and cooling degree days during the evaluation
    period, not genuine advance weather forecasts.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX

# Define portable repository paths for reproducibility.
ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"

OUT = ROOT / "output" / "trend_stationarity_results"
OUT.mkdir(parents=True, exist_ok=True)

# Load the merged monthly electricity and weather data.
df = pd.read_csv(
    CLEAN / "electricity_sales_weather_2010_2025.csv",
    parse_dates=["date"]
)

df = df.set_index("date").sort_index().asfreq("MS")

expected = pd.date_range(
    "2010-01-01", "2025-12-01", freq="MS"
)

assert df.index.equals(expected), "Dates are incomplete."
assert not df[["sales_mwh", "CDD", "HDD"]].isna().any().any()
assert (df["sales_mwh"] > 0).all()

# 2. Split the sample
train = df.loc[:"2021-12"]
test = df.loc["2022-01":"2025-12"]

y_train = np.log(train["sales_mwh"])

# Center and scale weather variables using training data
weather_cols = ["CDD", "HDD"]
weather_mean = train[weather_cols].mean()
weather_std = train[weather_cols].std()

assert (weather_std > 0).all()

X_train = (
    train[weather_cols] - weather_mean
) / weather_std

X_test = (
    test[weather_cols] - weather_mean
) / weather_std

# 3. Fit weather-adjusted seasonal SARIMAX
model = SARIMAX(
    y_train,
    exog=X_train,
    order=(0, 1, 1),
    seasonal_order=(0, 1, 1, 12),
    trend="n",
    enforce_stationarity=True,
    enforce_invertibility=True
)

fit = model.fit(
    disp=False,
    method="powell",
    maxiter=1000
)

print("MODEL CONVERGED:",
      fit.mle_retvals.get("converged", False))

print(fit.summary())

# 4. Conditional forecasts for 2022–2025
forecast = fit.get_forecast(
    steps=len(test),
    exog=X_test
)

# These are exponentiated log forecasts.
# They are not bias-corrected conditional means.
predictions = np.exp(
    forecast.predicted_mean.to_numpy()
)

results = pd.DataFrame({
    "date": test.index,
    "actual_mwh": test["sales_mwh"].to_numpy(),
    "weather_adjusted_mwh": predictions
})

results["error_mwh"] = (
    results["actual_mwh"]
    - results["weather_adjusted_mwh"]
)

mae = np.mean(np.abs(results["error_mwh"]))
rmse = np.sqrt(np.mean(results["error_mwh"] ** 2))
bias = results["error_mwh"].mean()

print("\nWEATHER-ADJUSTED HOLDOUT RESULTS")
print(f"MAE (million MWh): {mae / 1e6:.4f}")
print(f"RMSE (million MWh): {rmse / 1e6:.4f}")
print(f"Mean error (million MWh): {bias / 1e6:.4f}")

# 5. Save the weather-adjusted forecast results.
results.to_csv(
    OUT / "weather_adjusted_forecasts.csv",
    index=False
)

# 6. Create a comparison figure
plt.figure(figsize=(11, 5))

plt.plot(
    test.index,
    test["sales_mwh"] / 1e6,
    label="Actual electricity sales"
)

plt.plot(
    test.index,
    predictions / 1e6,
    label="Weather-adjusted conditional forecast"
)

plt.xlabel("Date")
plt.ylabel("Commercial electricity sales (million MWh)")
plt.title("Weather-adjusted electricity sales, 2022–2025")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUT / "weather_adjusted_forecast.png",
    dpi=180
)

plt.close()

print("\nResults saved in:", OUT.resolve())
