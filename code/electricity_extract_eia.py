# ==========================================================
# ECON 5371 - Electricity Demand Forecasting
# Author: Sergio O. Perez
#
# Purpose:
# Extract monthly U.S. commercial electricity sales
# directly from the verified original EIA workbook.
#
# Input:
# data/raw/sales_revenue.xlsx
#
# Output:
# data/clean/eia_extracted_2010_2025.csv
# ==========================================================

from pathlib import Path
import pandas as pd

# Define portable repository paths.
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"

CLEAN.mkdir(parents=True, exist_ok=True)

# Extract Year, Month, and Commercial Electricity Sales
# from the original EIA US-YTD worksheet.
df = pd.read_excel(
    RAW / "sales_revenue.xlsx",
    sheet_name="US-YTD",
    skiprows=3,
    header=None,
    usecols=[0, 1, 8]
)

df.columns = ["year", "month", "sales_mwh"]

# Convert observations to numeric values.
for col in df.columns:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

df = df.dropna()

# Restrict observations to January 2010–December 2025.
df = df.loc[
    df["year"].between(2010, 2025)
    & df["month"].between(1, 12)
].copy()

# Construct monthly dates.
df["date"] = pd.to_datetime({
    "year": df["year"].astype(int),
    "month": df["month"].astype(int),
    "day": 1
})

# Retain the variables required for forecasting.
df = df[["date", "sales_mwh"]]

df = df.sort_values("date").reset_index(drop=True)

# Validate the complete monthly sample.
expected_dates = pd.date_range(
    "2010-01-01",
    "2025-12-01",
    freq="MS"
)

assert len(df) == 192
assert df["date"].is_unique
assert pd.DatetimeIndex(df["date"]).equals(expected_dates)
assert df["sales_mwh"].notna().all()
assert (df["sales_mwh"] > 0).all()

# Compare extracted observations against the original
# validated research dataset.
reference = pd.read_csv(
    CLEAN / "commercial_electricity_2010_2025.csv",
    parse_dates=["date"]
)

reference = reference.sort_values("date").reset_index(drop=True)

pd.testing.assert_frame_equal(
    df,
    reference[["date", "sales_mwh"]],
    check_dtype=False,
    check_exact=True
)

# Save separately to preserve the original research data.
df["sales_mwh"] = df["sales_mwh"].astype("int64")

df.to_csv(
    CLEAN / "eia_extracted_2010_2025.csv",
    index=False
)

print("\nEIA DATA EXTRACTION SUCCESSFUL")
print("Total observations:", len(df))
print("Exact matches: 192")
print("Missing observations: 0")
print("Maximum absolute difference: 0 MWh")

print("\nFirst five observations:")
print(df.head())

print("\nLast five observations:")
print(df.tail())

print("\nResults saved to:")
print(CLEAN / "eia_extracted_2010_2025.csv")
