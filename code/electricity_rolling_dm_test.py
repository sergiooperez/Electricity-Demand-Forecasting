"""
ECON 5371: Time-Series Forecasting
Author: Sergio O. Perez
University of Texas at El Paso

Purpose:
    Compare the forecasting accuracy of the selected
    seasonal SARIMA model and the seasonal-naive
    benchmark using a Diebold-Mariano-style test.

Input:
    output/trend_stationarity_results/
    rolling_origin_forecasts.csv

Output:
    output/trend_stationarity_results/
    rolling_dm_comparison.csv

Evaluation period:
    January 2018 through December 2019.

Forecast horizon:
    One month ahead, with 24 paired forecast errors.

Required libraries:
    numpy, pandas, scipy, statsmodels.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from statsmodels.stats.diagnostic import acorr_ljungbox

# Define portable repository paths.
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "trend_stationarity_results"
OUT.mkdir(parents=True, exist_ok=True)

# Load previously generated rolling-origin forecasts.
FILE = OUT / "rolling_origin_forecasts.csv"
df = pd.read_csv(FILE)


# 2. Select the two models
PRIMARY = "Seasonal SARIMA"
BENCHMARK = "Seasonal naive"

df = df[df["model"].isin([PRIMARY, BENCHMARK])].copy()

# 3. Match forecast errors by month
errors = df.pivot(
    index="date",
    columns="model",
    values="error_mwh"
).sort_index()

errors = errors[[PRIMARY, BENCHMARK]].dropna()

if len(errors) != 24:
    raise ValueError(
        f"Expected 24 paired monthly forecasts, found {len(errors)}."
    )

# 4. Calculate squared-error loss differential
# Negative values favor the primary SARIMA model.
d = (
    errors[PRIMARY].to_numpy() ** 2
    - errors[BENCHMARK].to_numpy() ** 2
)

n = len(d)
mean_d = np.mean(d)
sd_d = np.std(d, ddof=1)

# One-step-ahead forecasts: conventional DM statistic
dm_stat = mean_d / (sd_d / np.sqrt(n))
p_value = 2 * student_t.sf(abs(dm_stat), df=n - 1)

# 5. Compare forecast accuracy
mae_primary = np.mean(np.abs(errors[PRIMARY])) / 1e6
mae_naive = np.mean(np.abs(errors[BENCHMARK])) / 1e6

rmse_primary = np.sqrt(np.mean(errors[PRIMARY] ** 2)) / 1e6
rmse_naive = np.sqrt(np.mean(errors[BENCHMARK] ** 2)) / 1e6

print("\nROLLING-ORIGIN FORECAST COMPARISON")
print("Evaluation period: January 2018–December 2019")
print("Forecast horizon: one month ahead")
print("Paired forecasts:", n)

print("\nMODEL ACCURACY (million MWh)")
print(f"Primary SARIMA MAE: {mae_primary:.4f}")
print(f"Seasonal naive MAE: {mae_naive:.4f}")
print(f"Primary SARIMA RMSE: {rmse_primary:.4f}")
print(f"Seasonal naive RMSE: {rmse_naive:.4f}")

print("\nDIEBOLD-MARIANO COMPARISON")
print(f"Test statistic: {dm_stat:.4f}")
print(f"Approximate p-value: {p_value:.4f}")
print(f"Mean squared-loss differential: {mean_d:.4e}")

if mean_d < 0:
    print("Direction: favors primary SARIMA")
else:
    print("Direction: favors seasonal naive")

print(
    "\nNote: This one-step-ahead DM-style statistic uses "
    "the sample variance of loss differentials. "
    "Inspect serial correlation before treating "
    "the p-value as definitive."
)

from statsmodels.stats.diagnostic import acorr_ljungbox

# Test serial correlation in the squared-loss differences
lb = acorr_ljungbox(
    d,
    lags=[1, 3, 6],
    return_df=True
)

print("\nLOSS DIFFERENTIAL SERIAL CORRELATION")
print(lb.to_string())

# Save forecast comparison results to reproduce Table 12.
dm_results = pd.DataFrame({
    "evaluation_period": ["2018-2019"],
    "forecast_horizon": [1],
    "paired_forecasts": [n],
    "sarima_mae_million_mwh": [mae_primary],
    "naive_mae_million_mwh": [mae_naive],
    "sarima_rmse_million_mwh": [rmse_primary],
    "naive_rmse_million_mwh": [rmse_naive],
    "dm_statistic": [dm_stat],
    "p_value": [p_value],
    "mean_squared_loss_difference": [mean_d],
    "significant_at_5_percent": [p_value < 0.05]
})

dm_results.to_csv(
    OUT / "rolling_dm_comparison.csv",
    index=False
)

# Check serial correlation in the squared-loss differences.
lb_results = acorr_ljungbox(
    d,
    lags=[1, 3, 6],
    return_df=True
)

lb_results.to_csv(
    OUT / "rolling_dm_ljung_box.csv",
    index_label="lag"
)

print("\nLJUNG-BOX TESTS OF LOSS DIFFERENCES")
print(lb_results)

print("\nResults saved to:", OUT)
