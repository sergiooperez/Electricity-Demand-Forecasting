"""
ECON 5371: Time-Series Forecasting
Author: Sergio O. Perez
University of Texas at El Paso

Purpose:
    Prepare monthly U.S. commercial electricity sales
    for time-series analysis and forecasting.

Input:
    Commercial Electricity Sales_2010_to_2025.csv

Outputs:
    Cleaned electricity sales and statistical analysis.
"""

from pathlib import Path
import pandas as pd

# Define portable project paths so the analysis can
# be reproduced on another computer.
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"
OUT = ROOT / "output"

CLEAN.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

# Load the electricity sales dataset.
df = pd.read_csv(
    CLEAN / "Commercial Electricity Sales_2010_to_2025.csv",
    skiprows=2,
    thousands=","
)

# Convert MONTH to numeric
df["MONTH"] = pd.to_numeric(df["MONTH"], errors="coerce")

# Keep only January 2010 through December 2025
df = df[
    (df["Year"] >= 2010) &
    (df["Year"] <= 2025) &
    (df["MONTH"].between(1, 12))
].copy()

# Create the date column
df["date"] = pd.to_datetime({
    "year": df["Year"],
    "month": df["MONTH"],
    "day": 1
})

# Keep only the variables needed
df = df[["date", "Megawatthours"]]

# Rename electricity sales column
df = df.rename(columns={
    "Megawatthours": "sales_mwh"
})

# Sort observations chronologically
df = df.sort_values("date").reset_index(drop=True)

# Display the first and last five observations
print(df.head())
print(df.tail())

# Verify that the dataset contains 192 consecutive months.
expected_dates = pd.date_range(
    start="2010-01-01",
    end="2025-12-01",
    freq="MS"
)

assert len(df) == 192, "Incorrect number of observations."
assert pd.DatetimeIndex(df["date"]).equals(expected_dates), "Incorrect monthly dates."
assert df["sales_mwh"].notna().all(), "Missing electricity sales."
assert (df["sales_mwh"] > 0).all(), "Nonpositive electricity sales."

print("Number of observations:", len(df))
print("Data validation successful.")

# Save the processed dataset for subsequent forecasting models.
df.to_csv(
    CLEAN / "commercial_electricity_2010_2025.csv",
    index=False
)

print("Clean dataset successfully created!")
