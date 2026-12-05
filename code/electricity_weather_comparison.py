"""
ECON 5371: Time-Series Forecasting
Author: Sergio O. Perez
University of Texas at El Paso

Purpose:
    Compare baseline SARIMA forecasts with weather-adjusted
    SARIMAX forecasts to evaluate whether heating and cooling
    degree days improve conditional forecast accuracy.

Input:
    data/clean/electricity_sales_weather_2010_2025.csv

Outputs:
    Model comparison tables, monthly forecasts,
    and forecast comparison figures.

Output directory:
    output/trend_stationarity_results/

Estimation period:
    January 2010 through December 2021.

Evaluation period:
    January 2022 through December 2025.

Note:
    Weather-adjusted forecasts incorporate observed
    weather conditions during the evaluation period.
    They are conditional forecasts rather than
    genuine ex ante predictions.

Required libraries:
    numpy, pandas, matplotlib, statsmodels.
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

# 1. LOAD AND VERIFY DATA
df = pd.read_csv(
    CLEAN / "electricity_sales_weather_2010_2025.csv",
    parse_dates=["date"]
)

df = df.set_index("date").sort_index().asfreq("MS")

expected = pd.date_range(
    "2010-01-01", "2025-12-01", freq="MS"
)

assert df.index.equals(expected)
assert df.index.is_unique
assert not df[["sales_mwh", "CDD", "HDD"]].isna().any().any()
assert (df["sales_mwh"] > 0).all()

# 2. ESTIMATION AND EVALUATION PERIODS
train = df.loc["2010-01":"2021-12"]
test = df.loc["2022-01":"2025-12"]

assert len(train) == 144
assert len(test) == 48

y_train = np.log(train["sales_mwh"])

# Standardize weather with training-period statistics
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

# 3. FIT TWO OTHERWISE IDENTICAL MODELS
def fit_model(exog=None):
    model = SARIMAX(
        y_train,
        exog=exog,
        order=(0, 1, 1),
        seasonal_order=(0, 1, 1, 12),
        trend="n",
        enforce_stationarity=True,
        enforce_invertibility=True
    )

    return model.fit(
        disp=False,
        method="powell",
        maxiter=1000
    )

print("Estimating baseline SARIMA...")
baseline_fit = fit_model()

print("Estimating weather-adjusted SARIMAX...")
weather_fit = fit_model(X_train)

baseline_ok = bool(
    baseline_fit.mle_retvals.get("converged", False)
)

weather_ok = bool(
    weather_fit.mle_retvals.get("converged", False)
)

print("\nCONVERGENCE CHECK")
print("Baseline SARIMA:", baseline_ok)
print("Weather-adjusted SARIMAX:", weather_ok)

if not (baseline_ok and weather_ok):
    raise RuntimeError(
        "At least one model did not converge. "
        "Investigate before comparing results."
    )

# 4. FORECAST JANUARY 2022–DECEMBER 2025
baseline_log = baseline_fit.get_forecast(
    steps=len(test)
).predicted_mean

weather_log = weather_fit.get_forecast(
    steps=len(test),
    exog=X_test
).predicted_mean

# Consistent exponentiated log point forecasts.
# These are not bias-corrected conditional means.
baseline_pred = np.exp(
    np.asarray(baseline_log)
)

weather_pred = np.exp(
    np.asarray(weather_log)
)

actual = test["sales_mwh"].to_numpy()

# 5. COMPUTE FORECAST ACCURACY
def evaluate(name, predicted):
    error = actual - predicted

    return {
        "Model": name,
        "MAE_million_MWh": (
            np.mean(np.abs(error)) / 1e6
        ),
        "RMSE_million_MWh": (
            np.sqrt(np.mean(error ** 2)) / 1e6
        ),
        "Mean_error_million_MWh": (
            np.mean(error) / 1e6
        ),
        "Underpredicted_months": int(
            np.sum(error > 0)
        )
    }

comparison = pd.DataFrame([
    evaluate("Baseline SARIMA", baseline_pred),
    evaluate("Weather-adjusted SARIMAX", weather_pred)
])

print("\nWEATHER ROBUSTNESS COMPARISON")
print(comparison.to_string(index=False))

# 6. SAVE MONTHLY FORECASTS
monthly = pd.DataFrame({
    "date": test.index,
    "actual_mwh": actual,
    "baseline_forecast_mwh": baseline_pred,
    "weather_forecast_mwh": weather_pred
})

monthly["baseline_error_mwh"] = (
    actual - baseline_pred
)

monthly["weather_error_mwh"] = (
    actual - weather_pred
)

comparison.to_csv(
    OUT / "weather_model_comparison.csv",
    index=False
)

monthly.to_csv(
    OUT / "weather_model_monthly_forecasts.csv",
    index=False
)

# 7. CREATE COMPARISON FIGURE
plt.figure(figsize=(12, 6))

plt.plot(
    test.index,
    actual / 1e6,
    label="Actual sales",
    linewidth=2
)

plt.plot(
    test.index,
    baseline_pred / 1e6,
    label="Baseline SARIMA"
)

plt.plot(
    test.index,
    weather_pred / 1e6,
    label="Weather-adjusted SARIMAX"
)

plt.title(
    "U.S. Commercial Electricity Sales: "
    "Weather Robustness, 2022–2025"
)

plt.xlabel("Year")
plt.ylabel("Million MWh")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUT / "weather_model_comparison.png",
    dpi=180
)

plt.close()

print("Results saved in:", OUT.resolve())
