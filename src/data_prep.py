"""Data loading, cleaning, feature engineering, and customer aggregation."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
CLAIMS_CSV = PROCESSED_DIR / "claims_clean.csv"
CUSTOMERS_CSV = PROCESSED_DIR / "customers_segmented.csv"

LONG_CLAIM_CUTOFF = 10
MATURE_COHORT_MAX_YEAR = 2007
PCT_DIS_COLS = [f"Pct_dis{i}" for i in range(1, 22)]
AGE_BINS = [0, 30, 40, 50, 60, float("inf")]
AGE_LABELS = ["Under 30", "30-39", "40-49", "50-59", "60+"]


def get_mode(series: pd.Series):
    """Return the most frequent non-null value in a series, or NaN if empty."""
    mode_values = series.dropna().mode()
    return mode_values.iloc[0] if len(mode_values) > 0 else np.nan


def clean_claims_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw disability claims records and engineer analytical features."""
    claims = df.copy()

    # Standardize text fields
    claims["District"] = claims["District"].astype(str).str.strip()

    # Demographic and timing features
    claims["Age_at_claim"] = claims["Claim_year"] - claims["Birth_year"]
    claims["Age_group"] = pd.cut(
        claims["Age_at_claim"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
        right=False,
    )
    claims["Sex_label"] = claims["Sex"].map({1: "Male", 2: "Female"}).fillna("Unknown")
    claims["Years_to_end_age"] = (claims["End_age"] - claims["Age_at_claim"]).clip(lower=0)

    # Duration and disability severity (Pct_dis1..Pct_dis21 are annual disability rates)
    claims["Long_claim"] = claims["Duration"] >= LONG_CLAIM_CUTOFF
    claims["Cumulative_Disability"] = claims[PCT_DIS_COLS].sum(axis=1)
    claims["Avg_Disability_Intensity"] = (
        claims["Cumulative_Disability"] / claims["Duration"].replace(0, np.nan)
    ).fillna(0.0)

    # Financial exposure proxy: annual annuity weighted by cumulative disability years
    claims["Estimated_Total_Payout"] = claims["Annuity"] * claims["Cumulative_Disability"]

    # Channel & Broker formatting (preserve missing brokers as Direct / Unassigned)
    has_broker = claims["Broker"].notna()
    claims["Channel"] = np.where(has_broker, "Broker", "Direct / Unassigned")
    claims["Broker_ID"] = np.where(
        has_broker,
        claims["Broker"].fillna(-1).astype("int64").astype(str),
        "Direct / Unassigned",
    )

    # Cohort flag for right-censoring sensitivity checks (observation window ends in 2017)
    claims["Is_Mature_Cohort"] = claims["Claim_year"] <= MATURE_COHORT_MAX_YEAR

    return claims


def aggregate_customer_data(claims: pd.DataFrame) -> pd.DataFrame:
    """Aggregate claim-level records to one row per unique insurance contract."""
    customers = (
        claims.groupby("Contract_number", as_index=False)
        .agg(
            Claims_Count=("Duration", "size"),
            Avg_Duration=("Duration", "mean"),
            Max_Duration=("Duration", "max"),
            Avg_Annuity=("Annuity", "mean"),
            Total_Annuity=("Annuity", "sum"),
            Avg_Cumulative_Disability=("Cumulative_Disability", "mean"),
            Avg_Disability_Intensity=("Avg_Disability_Intensity", "mean"),
            Total_Estimated_Payout=("Estimated_Total_Payout", "sum"),
            Long_Claim_Share=("Long_claim", "mean"),
            Any_Long_Claim=("Long_claim", "any"),
            Avg_Age_At_Claim=("Age_at_claim", "mean"),
            First_Claim_Year=("Claim_year", "min"),
            Sex=("Sex", "first"),
            Sex_label=("Sex_label", "first"),
            District=("District", get_mode),
            Broker_ID=("Broker_ID", get_mode),
            Channel=("Channel", get_mode),
        )
    )
    return customers


def load_claims(path: Path | str = CLAIMS_CSV) -> pd.DataFrame:
    """Load the cleaned claim-level dataset."""
    df = pd.read_csv(path, dtype={"Broker_ID": str, "Postalcode": str})
    df["Age_group"] = pd.Categorical(df["Age_group"], categories=AGE_LABELS, ordered=True)
    return df


def load_customers(path: Path | str = CUSTOMERS_CSV) -> pd.DataFrame:
    """Load the cleaned and segmented customer-level dataset."""
    return pd.read_csv(path, dtype={"Broker_ID": str})


def build_clean_claims_csv(
    input_excel: Path | str,
    sheet_name: str | int = 0,
    output_csv: Path | str = CLAIMS_CSV,
) -> pd.DataFrame:
    """Read an Excel claims file, clean it, and write a portable CSV."""
    raw_df = pd.read_excel(input_excel, sheet_name=sheet_name)
    cleaned = clean_claims_dataframe(raw_df)
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output_path, index=False)
    return cleaned


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean raw disability claims Excel into CSV.")
    parser.add_argument("--input", required=True, help="Path to source Excel file.")
    parser.add_argument("--sheet", default=0, help="Excel sheet name or index (default: 0).")
    parser.add_argument("--output", default=str(CLAIMS_CSV), help="Output CSV path.")
    args = parser.parse_args()
    df_out = build_clean_claims_csv(args.input, sheet_name=args.sheet, output_csv=args.output)
    print(f"Saved {len(df_out):,} cleaned claim records to {args.output}")
