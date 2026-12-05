"""
ECON 5371: Time-Series Forecasting
Author: Sergio O. Perez
University of Texas at El Paso

Purpose:
    Conduct an exploratory fixed-origin Diebold-Mariano
    comparison of electricity demand forecasts.

Inputs:
    output/table9_all_model_forecasts.csv
    data/clean/Commercial Electricity Sales_2010_to_2025.csv

Status:
    Archived exploratory analysis.

Methodological limitation:
    The original fixed-origin comparison requires
    additional verification of paired forecast losses,
    forecast horizons, and statistical inference.

    Consequently, these results are excluded from
    the final research paper.

    The retained Diebold-Mariano comparison is
    implemented in electricity_rolling_dm_test.py.

Replication:
    This script is not required to reproduce the
    final reported research findings.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

# --------------------------------------------------
# 1. Files and selected primary model
# --------------------------------------------------
# Define repository paths from the archive directory.
ROOT = Path(__file__).resolve().parents[2]

FORECAST_FILE = ROOT / "output" / "table9_all_model_forecasts.csv"

SALES_FILE = (
    ROOT / "data" / "clean" /
    "Commercial Electricity Sales_2010_to_2025.csv"
)

PRIMARY_MODEL = "SARIMA(0, 1, 1)x(0, 1, 1, 12)"

df = pd.read_csv(FORECAST_FILE)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

# --------------------------------------------------
# 2. Read historical monthly sales
# --------------------------------------------------
raw = pd.read_csv(SALES_FILE, skiprows=2).iloc[:, :3].copy()
raw.columns = ["Year", "MONTH", "sales_mwh"]

for col in ["Year", "MONTH"]:
    raw[col] = pd.to_numeric(raw[col], errors="coerce")

raw["sales_mwh"] = pd.to_numeric(
    raw["sales_mwh"].astype(str).str.replace(",", "", regex=False),
    errors="coerce"
)

raw = raw.dropna(subset=["Year", "MONTH", "sales_mwh"])

raw["date"] = pd.to_datetime(
    dict(
        year=raw["Year"].astype(int),
        month=raw["MONTH"].astype(int),
        day=1
    )
)

sales = raw.set_index("date")["sales_mwh"].sort_index()

# --------------------------------------------------
# 3. Construct fixed-origin seasonal naive forecasts
#    using only 2021 monthly observations
# --------------------------------------------------
df = df.loc[
    df["date"].between("2022-01-01", "2025-12-01")
].copy()

if len(df) != 48:
    raise ValueError("Expected exactly 48 evaluation months.")

if PRIMARY_MODEL not in df.columns:
    raise ValueError(f"Primary model not found: {PRIMARY_MODEL}")

df["seasonal_naive"] = [
    sales.loc[pd.Timestamp(2021, d.month, 1)]
    for d in df["date"]
]

# --------------------------------------------------
# 4. Forecast errors and squared-error losses
# --------------------------------------------------
actual = df["Actual_MWh"].to_numpy(dtype=float)
primary = df[PRIMARY_MODEL].to_numpy(dtype=float)
naive = df["seasonal_naive"].to_numpy(dtype=float)

if not np.isfinite(np.concatenate([actual, primary, naive])).all():
    raise ValueError("Missing or invalid forecast values.")

e_primary = actual - primary
e_naive = actual - naive

loss_diff = e_primary**2 - e_naive**2

# Positive mean: seasonal naive has lower MSE
# Negative mean: primary SARIMA has lower MSE

# --------------------------------------------------
# 5. DM statistic with HAC variance
#    Descriptive approximation for 48-step fixed-origin
#    forecast paths
# --------------------------------------------------
def hac_variance_of_mean(x, max_lag=12):
    x = np.asarray(x, dtype=float)
    n = len(x)
    centered = x - x.mean()

    gamma0 = np.dot(centered, centered) / n
    long_run_variance = gamma0

    for lag in range(1, max_lag + 1):
        gamma = np.dot(
            centered[lag:],
            centered[:-lag]
        ) / n

        weight = 1 - lag / (max_lag + 1)
        long_run_variance += 2 * weight * gamma

    return long_run_variance / n

variance = hac_variance_of_mean(loss_diff, max_lag=12)

if variance <= 0:
    raise ValueError("Nonpositive estimated long-run variance.")

dm_stat = loss_diff.mean() / np.sqrt(variance)
p_value = 2 * student_t.sf(abs(dm_stat), df=len(df) - 1)

# --------------------------------------------------
# 6. Forecast accuracy
# --------------------------------------------------
def accuracy(errors):
    return (
        np.mean(np.abs(errors)) / 1e6,
        np.sqrt(np.mean(errors**2)) / 1e6
    )

primary_mae, primary_rmse = accuracy(e_primary)
naive_mae, naive_rmse = accuracy(e_naive)

print("\nFIXED-ORIGIN FORECAST COMPARISON")
print("Evaluation: January 2022–December 2025")
print("Primary model:", PRIMARY_MODEL)

print("\nMODEL ACCURACY (million MWh)")
print(f"Primary SARIMA MAE: {primary_mae:.4f}")
print(f"Primary SARIMA RMSE: {primary_rmse:.4f}")
print(f"Seasonal naive MAE: {naive_mae:.4f}")
print(f"Seasonal naive RMSE: {naive_rmse:.4f}")

print("\nDIEBOLD-MARIANO-STYLE COMPARISON")
print(f"Test statistic: {dm_stat:.4f}")
print(f"Approximate p-value: {p_value:.4f}")
print(f"Mean squared-loss differential: {loss_diff.mean():.4e}")

print(
    "\nNote: This is an exploratory HAC loss-differential "
    "comparison of two 48-month fixed-origin forecast paths. "
    "It should not be interpreted as a conventional "
    "rolling-origin DM test."
)

df.to_csv("dm_fixed_origin_comparison.csv", index=False)
print("\nSaved: dm_fixed_origin_comparison.csv")