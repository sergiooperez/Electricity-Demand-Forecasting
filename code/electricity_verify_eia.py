# ==========================================================
# ECON 5371 - Electricity Demand Forecasting
# Purpose: Verify original EIA workbooks against the
# validated electricity sales research dataset.
# ==========================================================

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Load the validated research dataset.
reference = pd.read_csv(
    ROOT / "data" / "clean" /
    "commercial_electricity_2010_2025.csv",
    parse_dates=["date"]
)

assert len(reference) == 192
assert reference["date"].is_unique
assert reference["sales_mwh"].notna().all()

# Identify the three candidate EIA workbooks.
files = [
    Path.home() / "Desktop/Github/sales_revenue.xlsx",
    Path.home() / "Downloads/sales_revenue.xlsx",
    Path.home() / "Downloads/sales_revenue(1).xlsx"
]

for file in files:

    print("\n" + "=" * 60)
    print("WORKBOOK:", file)

    if not file.exists():
        print("File not found.")
        continue

    # Extract Year, Month, and Commercial Sales.
    raw = pd.read_excel(
        file,
        sheet_name="US-YTD",
        skiprows=3,
        header=None,
        usecols=[0, 1, 8]
    )

    raw.columns = ["year", "month", "sales_mwh"]

    # Convert the original values to numeric format.
    for col in raw.columns:
        raw[col] = pd.to_numeric(
            raw[col], errors="coerce"
        )

    raw = raw.dropna()

    # Restrict the dataset to the research period.
    raw = raw.loc[
        raw["year"].between(2010, 2025)
        & raw["month"].between(1, 12)
    ].copy()

    raw["date"] = pd.to_datetime({
        "year": raw["year"].astype(int),
        "month": raw["month"].astype(int),
        "day": 1
    })

    # Match workbook observations to research observations.
    comparison = reference.merge(
        raw[["date", "sales_mwh"]],
        on="date",
        how="left",
        suffixes=("_research", "_workbook"),
        validate="one_to_one"
    )

    comparison["difference"] = (
        comparison["sales_mwh_research"]
        - comparison["sales_mwh_workbook"]
    )

    matched = (
        comparison["difference"] == 0
    ).sum()

    missing = (
        comparison["sales_mwh_workbook"].isna()
    ).sum()

    different = (
        comparison["difference"].notna()
        & (comparison["difference"] != 0)
    ).sum()

    print("Workbook observations:", len(raw))
    print("Exact matches:", matched)
    print("Different observations:", different)
    print("Missing observations:", missing)

    print(
        "Maximum absolute difference:",
        comparison["difference"].abs().max()
    )

    if matched == 192 and missing == 0:
        print("RESULT: EXACT MATCH")
    else:
        print("RESULT: NOT AN EXACT MATCH")

        print(
            comparison.loc[
                comparison["difference"].isna()
                | (comparison["difference"] != 0)
            ].head(10).to_string(index=False)
        )
