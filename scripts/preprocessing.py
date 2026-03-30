import pandas as pd
import numpy as np

# =========================
# CONFIG
# =========================
INPUT_FILE = "raw_data.xlsx"
OUTPUT_FILE = "processed_data.csv"

TARGET_COL = "discharge_mean_cumecs"

# =========================
# LOAD DATA
# =========================
def load_data(file_path):
    df = pd.read_excel(file_path)

    # Standardize column names
    df.columns = [c.strip().lower() for c in df.columns]

    # Rename key columns
    df = df.rename(columns={
        "week_end": "date",
        "station": "reading_station",
        "discharge": TARGET_COL
    })

    return df


# =========================
# BASIC CLEANING
# =========================
def clean_data(df):
    df["date"] = pd.to_datetime(df["date"])

    df["reading_station"] = df["reading_station"].astype(str).str.strip().str.title()
    df["tributary"] = df["tributary"].astype(str).str.strip().str.title()

    # Remove negative discharge
    df.loc[df[TARGET_COL] < 0, TARGET_COL] = np.nan

    df = df.sort_values(["reading_station", "date"]).reset_index(drop=True)

    return df


# =========================
# FEATURE ENGINEERING
# =========================
def add_time_features(df):
    df["weekofyear"] = df["date"].dt.isocalendar().week.astype(int)
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year

    return df


def add_fourier_features(df, K=2):
    for k in range(1, K + 1):
        df[f"sin_{k}"] = np.sin(2 * np.pi * k * df["weekofyear"] / 52)
        df[f"cos_{k}"] = np.cos(2 * np.pi * k * df["weekofyear"] / 52)

    return df


def add_lag_features(df, max_lag=4):
    df = df.sort_values(["reading_station", "date"])

    for lag in range(1, max_lag + 1):
        df[f"lag{lag}"] = df.groupby("reading_station")[TARGET_COL].shift(lag)

    return df


# =========================
# SIMPLE IMPUTATION (ONLY BASIC)
# =========================
def simple_imputation(df):
    # Seasonal median fallback (safe + interpretable)
    df["weekofyear"] = df["date"].dt.isocalendar().week.astype(int)

    seasonal_median = (
        df.groupby(["reading_station", "weekofyear"])[TARGET_COL]
        .transform("median")
    )

    df[TARGET_COL] = df[TARGET_COL].fillna(seasonal_median)

    return df


# =========================
# MAIN PIPELINE
# =========================
def main():
    df = load_data(INPUT_FILE)
    df = clean_data(df)

    df = add_time_features(df)
    df = add_fourier_features(df, K=2)
    df = add_lag_features(df, max_lag=4)

    df = simple_imputation(df)

    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Processed data saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()