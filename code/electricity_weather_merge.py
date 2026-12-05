"""
ECON 5371: Time-Series Forecasting
Author: Sergio O. Perez
University of Texas at El Paso

Purpose:
    Merge monthly U.S. commercial electricity sales
    with NOAA heating and cooling degree days.

Inputs:
    data/clean/noaa_monthly_weather_2010_2025.csv
    data/clean/Commercial Electricity Sales_2010_to_2025.csv

Output:
    data/clean/electricity_sales_weather_2010_2025.csv

Sample period:
    January 2010 through December 2025.
"""

from pathlib import Path
import pandas as pd

# Define portable repository paths for reproducibility.
ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"

# Load cleaned NOAA weather data.
weather = pd.read_csv(
    CLEAN / "noaa_monthly_weather_2010_2025.csv",
    parse_dates=["date"]
)

# Load commercial electricity sales data.
sales = pd.read_csv(
    CLEAN / "Commercial Electricity Sales_2010_to_2025.csv",
    skiprows=2
)

# Keep the three original data columns
sales = sales.iloc[:, :3].copy()
sales.columns = ["Year", "MONTH", "sales_mwh"]

# Convert values to numeric
for col in ["Year", "MONTH"]:
    sales[col] = pd.to_numeric(
        sales[col], errors="coerce"
    )

sales["sales_mwh"] = pd.to_numeric(
    sales["sales_mwh"].astype(str).str.replace(
        ",", "", regex=False
    ),
    errors="coerce"
)

# Remove rows that aren't monthly observations
sales = sales.dropna(
    subset=["Year", "MONTH", "sales_mwh"]
)

sales = sales[sales["MONTH"].between(1, 12)]

# Construct monthly dates
sales["date"] = pd.to_datetime(
    dict(
        year=sales["Year"].astype(int),
        month=sales["MONTH"].astype(int),
        day=1
    )
)

# Keep the study period
sales = sales[
    sales["date"].between(
        "2010-01-01", "2025-12-01"
    )
]

# Merge the datasets by month
merged = sales[["date", "sales_mwh"]].merge(
    weather[["date", "CDD", "HDD"]],
    on="date",
    how="inner",
    validate="one_to_one"
).sort_values("date")

# Verify that the merged dataset contains all 192 months.
expected_dates = pd.date_range(
    start="2010-01-01",
    end="2025-12-01",
    freq="MS"
)

assert len(merged) == 192, "Incorrect number of observations."
assert pd.DatetimeIndex(merged["date"]).equals(expected_dates)
assert not merged.isna().any().any(), "Missing data."
assert (merged["sales_mwh"] > 0).all()
assert (merged["CDD"] >= 0).all()
assert (merged["HDD"] >= 0).all()

print("Merged dataset validation successful.")

# Save the merged dataset for weather-adjusted forecasting.
merged.to_csv(
    CLEAN / "electricity_sales_weather_2010_2025.csv",
    index=False
)

print("\nMERGED ELECTRICITY AND WEATHER DATA")
print(merged.head(12))
print("\nObservations:", len(merged))
print("\nMissing values:")
print(merged.isna().sum())
