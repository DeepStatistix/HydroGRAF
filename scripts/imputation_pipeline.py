import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from statsmodels.tsa.stattools import pacf
from xgboost import XGBRegressor

# =========================
# CONFIG
# =========================
TARGET_COL = "discharge_mean_cumecs"

# =========================
# FEATURE ENGINEERING
# =========================
def fourier_terms(weekofyear, K):
    w = np.asarray(weekofyear, dtype=float)
    out = {}
    for k in range(1, K + 1):
        out[f"sin_{k}"] = np.sin(2 * np.pi * k * w / 52.0)
        out[f"cos_{k}"] = np.cos(2 * np.pi * k * w / 52.0)
    return pd.DataFrame(out)


def build_features(df, max_lag, K):
    df = df.copy()

    df["weekofyear"] = df["date"].dt.isocalendar().week.astype(int)

    # Fourier features
    ft = fourier_terms(df["weekofyear"], K)
    df = pd.concat([df.reset_index(drop=True), ft.reset_index(drop=True)], axis=1)

    # Lag features
    for lag in range(1, max_lag + 1):
        df[f"lag{lag}"] = df.groupby("reading_station")[TARGET_COL].shift(lag)

    return df


# =========================
# LAG SELECTION (PACF)
# =========================
def suggest_lags(series, max_lag=52):
    series = pd.Series(series).dropna()

    if len(series) < max_lag + 5:
        return [4]

    pac = pacf(series, nlags=max_lag)
    threshold = 1.96 / np.sqrt(len(series))

    lags = [lag for lag in range(1, max_lag + 1) if abs(pac[lag]) > threshold]

    return lags if lags else [4]


# =========================
# MODEL SELECTION
# =========================
def evaluate_config(df, max_lag, K):
    df_feat = build_features(df, max_lag, K)

    feat_cols = [c for c in df_feat.columns if c not in ["date", "reading_station", TARGET_COL]]

    mask = df_feat[TARGET_COL].notna()
    mask &= df_feat[feat_cols].notna().all(axis=1)

    X = df_feat.loc[mask, feat_cols].values
    y = df_feat.loc[mask, TARGET_COL].values

    if len(y) < 100:
        return np.inf

    split = int(0.8 * len(y))

    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X[:split], y[:split])

    pred = model.predict(X[split:])
    return mean_absolute_error(y[split:], pred)


def select_best_config(df):
    lag_candidates = suggest_lags(df[TARGET_COL])
    lag_grid = list(set([4, 12, 26, max(lag_candidates)]))

    K_grid = [1, 2, 3]

    best_score = np.inf
    best_L, best_K = 4, 1

    for L in lag_grid:
        for K in K_grid:
            score = evaluate_config(df, L, K)
            if score < best_score:
                best_score = score
                best_L, best_K = L, K

    return best_L, best_K


# =========================
# ENSEMBLE IMPUTATION
# =========================
def ensemble_impute(X_train, y_train, X_pred, n_models=10):
    preds = []

    for i in range(n_models):
        model = XGBRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42 + i
        )
        model.fit(X_train, y_train)
        preds.append(model.predict(X_pred))

    preds = np.vstack(preds)

    mean_pred = preds.mean(axis=0)
    lower = np.percentile(preds, 5, axis=0)
    upper = np.percentile(preds, 95, axis=0)

    return mean_pred, lower, upper


# =========================
# MAIN IMPUTATION FUNCTION
# =========================
def impute_station(df_station):
    df_station = df_station.sort_values("date").copy()

    # Trim to observed range
    if df_station[TARGET_COL].notna().any():
        start = df_station.loc[df_station[TARGET_COL].notna(), "date"].min()
        end = df_station.loc[df_station[TARGET_COL].notna(), "date"].max()
        df_station = df_station[(df_station["date"] >= start) & (df_station["date"] <= end)]

    # Select config
    L, K = select_best_config(df_station)

    df_feat = build_features(df_station, L, K)

    feat_cols = [c for c in df_feat.columns if c not in ["date", "reading_station", TARGET_COL]]

    # Prepare masks
    train_mask = df_feat[TARGET_COL].notna()
    train_mask &= df_feat[feat_cols].notna().all(axis=1)

    pred_mask = df_feat[TARGET_COL].isna()

    df_feat["was_imputed"] = False

    if train_mask.sum() < 20:
        # fallback
        seasonal = df_feat.groupby("weekofyear")[TARGET_COL].transform("median")
        df_feat.loc[pred_mask, TARGET_COL] = seasonal[pred_mask]
        df_feat.loc[pred_mask, "was_imputed"] = True
        return df_feat

    # Model-based imputation
    X_train = df_feat.loc[train_mask, feat_cols]
    y_train = df_feat.loc[train_mask, TARGET_COL]

    X_pred = df_feat.loc[pred_mask, feat_cols]

    mean_pred, lower, upper = ensemble_impute(X_train, y_train, X_pred)

    df_feat.loc[pred_mask, TARGET_COL] = mean_pred
    df_feat.loc[pred_mask, "uncertainty_low"] = lower
    df_feat.loc[pred_mask, "uncertainty_high"] = upper
    df_feat.loc[pred_mask, "was_imputed"] = True

    return df_feat


# =========================
# PIPELINE
# =========================
def run_imputation(df):
    results = []

    grouped = df.groupby("reading_station")

    for station, g in tqdm(grouped):
        out = impute_station(g)
        results.append(out)

    return pd.concat(results).reset_index(drop=True)


# =========================
# BIAS CORRECTION (QM)
# =========================
def quantile_mapping(df):
    df["month"] = df["date"].dt.month

    corrected = []

    for stn, g in df.groupby("reading_station"):
        for m, gm in g.groupby("month"):
            obs = gm.loc[gm["was_imputed"] == False, TARGET_COL]
            imp_idx = gm.index[gm["was_imputed"] == True]

            if len(obs) < 20 or len(imp_idx) < 10:
                continue

            imp = gm.loc[imp_idx, TARGET_COL]

            q = np.linspace(0, 1, 1000)
            imp_q = np.quantile(imp, q)
            obs_q = np.quantile(obs, q)

            p = np.interp(imp, imp_q, q)
            corrected_vals = np.interp(p, q, obs_q)

            gm.loc[imp_idx, "discharge_bc"] = corrected_vals

            corrected.append(gm)

    df_out = pd.concat(corrected)

    # Fill observed
    df_out["discharge_bc"] = df_out["discharge_bc"].fillna(df_out[TARGET_COL])

    return df_out


# =========================
# MAIN SCRIPT
# =========================
if __name__ == "__main__":
    df = pd.read_csv("processed_data.csv", parse_dates=["date"])

    df_imputed = run_imputation(df)

    df_corrected = quantile_mapping(df_imputed)

    df_corrected.to_csv("final_imputed_data.csv", index=False)

    print("Imputation pipeline completed.")