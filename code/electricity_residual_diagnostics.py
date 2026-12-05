"""
ECON 5371: Time-Series Forecasting
Author: Sergio O. Perez
University of Texas at El Paso

Purpose:
    Evaluate residual autocorrelation for the
    validation-selected seasonal SARIMA model.

Input:
    data/clean/Commercial Electricity Sales_2010_to_2025.csv

Outputs:
    Model estimation summary and Ljung-Box diagnostics.

Output directory:
    output/trend_stationarity_results/

Estimation period:
    January 2010 through December 2021.

Model:
    SARIMA(0,1,1)(0,1,1,12)

Optimization:
    Powell method, maximum of 1,000 iterations.

Required libraries:
    numpy, pandas, statsmodels.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox

# Define portable repository paths for reproducibility.
ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"

OUT = ROOT / "output" / "trend_stationarity_results"
OUT.mkdir(parents=True, exist_ok=True)

# Load commercial electricity sales data.
raw = pd.read_csv(
    CLEAN / "Commercial Electricity Sales_2010_to_2025.csv",
    skiprows=2
)

raw = raw.iloc[:, :3].copy()
raw.columns = ["Year", "MONTH", "sales_mwh"]

raw["Year"] = pd.to_numeric(raw["Year"], errors="coerce")
raw["MONTH"] = pd.to_numeric(raw["MONTH"], errors="coerce")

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

y = raw.set_index("date").sort_index()["sales_mwh"]
y = y.loc["2010-01":"2021-12"].asfreq("MS")

if len(y) != 144 or y.isna().any() or (y <= 0).any():
    raise ValueError("Expected 144 complete positive monthly observations.")

log_y = np.log(y)

# Estimate the SARIMA model selected through
# the 2018–2019 rolling-origin validation.
model = SARIMAX(
    log_y,
    order=(0, 1, 1),
    seasonal_order=(0, 1, 1, 12),
    trend="n",
    enforce_stationarity=True,
    enforce_invertibility=True
)

# Use Powell optimization with up to 1,000 iterations
# to maintain consistency with the validation procedure.
fit = model.fit(
    disp=False,
    method="powell",
    maxiter=1000
)

print("Model converged:", fit.mle_retvals.get("converged"))
print(fit.summary())

# Remove initial observations affected by state-space initialization
burn = fit.loglikelihood_burn
residuals = pd.Series(fit.resid, index=log_y.index).iloc[burn:]

# Test residual autocorrelation at seasonal lags.
# Adjust for the two estimated moving-average parameters.
lb = acorr_ljungbox(
    residuals,
    lags=[12, 24],
    return_df=True,
    model_df=2
)

print("\nLJUNG-BOX RESIDUAL DIAGNOSTICS")
print(lb.to_string())

# Save residual diagnostics for replication.
lb.to_csv(
    OUT / "selected_sarima_ljung_box.csv",
    index_label="lag"
)

# Save the complete model estimation summary.
(OUT / "selected_sarima_model_summary.txt").write_text(
    fit.summary().as_text(),
    encoding="utf-8"
)

print("\nResults saved to:", OUT)