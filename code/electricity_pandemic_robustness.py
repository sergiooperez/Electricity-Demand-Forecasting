"""
ECON 5371: Time-Series Forecasting
Author: Sergio O. Perez
University of Texas at El Paso

Purpose:
    Evaluate whether a temporary pandemic intervention
    improves electricity demand forecasting after
    accounting for heating and cooling degree days.

Input:
    data/clean/electricity_sales_weather_2010_2025.csv

Outputs:
    Pandemic robustness comparison tables,
    monthly forecasts, and comparison figures.

Output directory:
    output/trend_stationarity_results/

Estimation period:
    January 2010 through December 2021.

Evaluation period:
    January 2022 through December 2025.

Pandemic intervention:
    March through December 2020.

Limitations:
    The intervention represents a temporary disruption,
    not the subsequent post-pandemic economic recovery.
    Weather-adjusted forecasts use realized weather data.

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

# 1. LOAD DATA
df = pd.read_csv(
    CLEAN / "electricity_sales_weather_2010_2025.csv",
    parse_dates=["date"]
)

df = df.set_index("date").sort_index().asfreq("MS")

expected = pd.date_range(
    "2010-01-01", "2025-12-01", freq="MS"
)

assert df.index.equals(expected)
assert not df[["sales_mwh", "CDD", "HDD"]].isna().any().any()
assert (df["sales_mwh"] > 0).all()

# 2. CREATE PANDEMIC INTERVENTION
# Temporary disruption: March–December 2020
df["covid_dummy"] = (
    (df.index >= "2020-03-01") &
    (df.index <= "2020-12-01")
).astype(int)

# 3. SPLIT THE DATA
train = df.loc["2010-01":"2021-12"]
test = df.loc["2022-01":"2025-12"]

assert len(train) == 144
assert len(test) == 48

y_train = np.log(train["sales_mwh"])

# Standardize weather variables using training data
weather_cols = ["CDD", "HDD"]
means = train[weather_cols].mean()
stds = train[weather_cols].std()

assert (stds > 0).all()

X_train_weather = (
    train[weather_cols] - means
) / stds

X_test_weather = (
    test[weather_cols] - means
) / stds

# Add the intervention indicator
X_train_covid = X_train_weather.copy()
X_train_covid["covid_dummy"] = train["covid_dummy"]

X_test_covid = X_test_weather.copy()
X_test_covid["covid_dummy"] = test["covid_dummy"]

# 4. DEFINE THE SARIMAX MODEL
def estimate_model(X):
    model = SARIMAX(
        y_train,
        exog=X,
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

# 5. ESTIMATE BOTH MODELS
print("Estimating weather-only model...")
fit_weather = estimate_model(X_train_weather)

print("Estimating weather + pandemic model...")
fit_covid = estimate_model(X_train_covid)

print("\nMODEL CONVERGENCE")
weather_ok = bool(
    fit_weather.mle_retvals.get("converged", False)
)
covid_ok = bool(
    fit_covid.mle_retvals.get("converged", False)
)

print("Weather-only:", weather_ok)
print("Weather + pandemic:", covid_ok)

if not (weather_ok and covid_ok):
    raise RuntimeError(
        "A model failed to converge. Review estimation."
    )

# 6. CONDITIONAL FORECASTS FOR 2022–2025
weather_forecast_log = fit_weather.get_forecast(
    steps=len(test),
    exog=X_test_weather
).predicted_mean

covid_forecast_log = fit_covid.get_forecast(
    steps=len(test),
    exog=X_test_covid
).predicted_mean

# Consistent exponentiated log point forecasts,
# without bias correction.
weather_pred = np.exp(
    np.asarray(weather_forecast_log)
)

covid_pred = np.exp(
    np.asarray(covid_forecast_log)
)

actual = test["sales_mwh"].to_numpy()

# 7. EVALUATE ACCURACY
def accuracy(name, predictions):
    errors = actual - predictions

    return {
        "Model": name,
        "MAE_million_MWh": np.mean(
            np.abs(errors)
        ) / 1e6,
        "RMSE_million_MWh": np.sqrt(
            np.mean(errors ** 2)
        ) / 1e6,
        "Mean_error_million_MWh": np.mean(
            errors
        ) / 1e6,
        "Underpredicted_months": int(
            np.sum(errors > 0)
        )
    }

comparison = pd.DataFrame([
    accuracy("Weather only", weather_pred),
    accuracy("Weather + pandemic", covid_pred)
])

print("\nPANDEMIC ROBUSTNESS COMPARISON")
print(comparison.to_string(index=False))

# 8. REPORT COVID COEFFICIENT AND INFERENCE
print("\nPANDEMIC COEFFICIENT")
print("Coefficient:", fit_covid.params["covid_dummy"])
print("Standard error:", fit_covid.bse["covid_dummy"])
print("Z-statistic:", fit_covid.tvalues["covid_dummy"])
print("P-value:", fit_covid.pvalues["covid_dummy"])
print("Covariance type:", fit_covid.cov_type)

# Save coefficient estimates and inference for replication.
covid_results = pd.DataFrame({
    "coefficient": [fit_covid.params["covid_dummy"]],
    "standard_error": [fit_covid.bse["covid_dummy"]],
    "z_statistic": [fit_covid.tvalues["covid_dummy"]],
    "p_value": [fit_covid.pvalues["covid_dummy"]],
    "covariance_type": [fit_covid.cov_type]
})

covid_results.to_csv(
    OUT / "pandemic_coefficient_diagnostics.csv",
    index=False
)

# 9. SAVE RESULTS
comparison.to_csv(
    OUT / "pandemic_model_comparison.csv",
    index=False
)

monthly = pd.DataFrame({
    "date": test.index,
    "actual_mwh": actual,
    "weather_forecast_mwh": weather_pred,
    "pandemic_adjusted_forecast_mwh": covid_pred
})

monthly.to_csv(
    OUT / "pandemic_model_monthly_forecasts.csv",
    index=False
)

# 10. CREATE FIGURE
plt.figure(figsize=(12, 6))

plt.plot(
    test.index,
    actual / 1e6,
    label="Actual electricity sales",
    linewidth=2
)

plt.plot(
    test.index,
    weather_pred / 1e6,
    label="Weather-only SARIMAX"
)

plt.plot(
    test.index,
    covid_pred / 1e6,
    label="Weather + pandemic SARIMAX"
)

plt.xlabel("Year")
plt.ylabel("Million MWh")
plt.title(
    "Pandemic Robustness Comparison, 2022–2025"
)

plt.legend()
plt.tight_layout()

plt.savefig(
    OUT / "pandemic_model_comparison.png",
    dpi=180
)

plt.close()

print("\nResults saved to:", OUT.resolve())
