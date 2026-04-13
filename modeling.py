"""
NBA Player Prop Model - Week 2
Regression Modeling: Ridge + XGBoost
====================================
Loads player_features.csv from Week 1 and trains per-target regression
models for PTS, REB, AST.

Install:
    pip install scikit-learn xgboost shap matplotlib pandas numpy joblib

Output:
    models/ridge_{target}.pk1      — trained Ridge models
    models/xgb_{target}.pk1        — trained XGBoost models
    models/scaler.pk1              — feature scaler
    results/eval_summary.csv       — MAE/RMSE for all models
    results/shap_{target}.png      — SHAP feature importance plots
"""

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from matplotlib.style.core import available

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# -- Config ---------------------------------------------------------------

TARGET_COLS = ["PTS", "REB", "AST"]

FEATURE_COLS = [
    # Rolling averages (core signal)
    "PTS_ROLL3", "PTS_ROLL5", "PTS_ROLL10",
    "REB_ROLL3", "REB_ROLL5", "REB_ROLL10",
    "AST_ROLL3", "AST_ROLL5", "AST_ROLL10",
    # Season averages (true talent baseline)
    "PTS_SEASON_AVG", "REB_SEASON_AVG", "AST_SEASON_AVG",
    # Usage and minutes
    "MIN", "USG_ROLL5", "MIN_SHARE_PROXY",
    # Matchup context
    "OPP_DRTG", "OPP_PACE",
    # Game context
    "IS_HOME", "IS_B2B", "DAYS_REST",
]

# Temporal split dates - train on 2021-22 + 2022-23, validate on first half
# of 2023-24, test on second half of 2023-24
TRAIN_END = "2023-04-10"    # end of 2022-23 regular season
VAL_END = "2023-12-31"      # first ~40 games of 2023-24
# Everything after VAL_END is test set

# -- Step 1: Load and split --------------------------------------------------

def load_and_split(path: str = "player_feature.csv"):
    df = pd.read_csv(path, parse_dates=["GAME_DATE"])

    # Drop rows where any feature is missing
    available = [c for c in FEATURE_COLS if c in df.columns]
    missing_feat = [c for c in FEATURE_COLS if c not in df.columns]
    if missing_feat:
        print(f"Missing feature columns (will skip): {missing_feat}")

    df = df.dropna(subset=available + TARGET_COLS)
    df = df.sort_values("GAME_DATE").reset_index(drop=True)

    train = df[df["GAME_DATE"] <= TRAIN_END].copy()
    val = df[(df["GAME_DATE"] > TRAIN_END) & (df["GAME_DATE"] <= VAL_END)].copy()
    test = df[df["GAME_DATE"] > VAL_END].copy()

    print(f"  Train: {len(train):,} rows  ({train['GAME_DATE'].min().date()} → {train['GAME_DATE'].max().date()})")
    print(f"  Val:   {len(val):,} rows  ({val['GAME_DATE'].min().date()} → {val['GAME_DATE'].max().date()})")
    print(f"  Test:  {len(test):,} rows  ({test['GAME_DATE'].min().date()} → {test['GAME_DATE'].max().date()})")

    return df, train, val, test, available

# -- Step 2: Ridge regression baseline ---------------------------------

def train_ridge(train, val, test, feature_cols):
    print("\n-- Ridge Regression ------------------------------")
    results = []
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[feature_cols])
    X_val = scaler.transform(val[feature_cols])
    X_test = scaler.transform(test[feature_cols])

    # Save scaler once (shared across targets)
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))

    for target in TARGET_COLS:
        y_train = train[target].values
        y_val = val[target].values
        y_test = test[target].values

        model = Ridge(alpha=10.0)
        model.fit(X_train, y_train)

        val_pred = model.predict(X_val)
        test_pred = model.predict(X_test)

        val_mae = mean_absolute_error(y_val, val_pred)
        test_mae = mean_absolute_error(y_test, test_pred)
        test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))

        print(f"  {target:3s}  val_MAE={val_mae:.3f}  test_MAE={test_mae:.3f}  test_RMSE={test_rmse:.3f}")

        joblib.dump(model, os.path.join(MODEL_DIR, f"ridge_{target}.pkl"))
        results.append({
            "model": "Ridge", "target": target,
            "val_MAE": round(val_mae, 4),
            "test_MAE": round(test_mae, 4),
            "test_RMSE": round(test_rmse, 4),
        })

    return results

# -- Step 3: XGBoost -----------------------------------------------------------------

def train_xgboost(train, val, test, feature_cols):
    print("\n── XGBoost ──────────────────────────────────────────────")
    results = []

    X_train = train[feature_cols].values
    X_val = val[feature_cols].values
    X_test = test[feature_cols].values

    for target in TARGET_COLS:
        y_train = train[target].values
        y_val = val[target].values
        y_test = test[target].values

        model = XGBRegressor(
            x_estimators = 400,
            learning_rate = 0.05,
            max_depth = 5,
            subsample = 0.8,
            colsample_bytree = 0.8,
            min_child_weight = 10,
            reg_lambda = 2.0,
            random_state = 42,
            eval_metric = "mae",
            early_stopping_rounds = 30,
            verbosity = 0,
        )

        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        val_pred = model.predict(X_val)
        test_pred = model.predict(X_test)

        val_mae = mean_absolute_error(y_val, val_pred)
        test_mae = mean_absolute_error(y_test, test_pred)
        test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))

        best_iter = model.best_iteration
        print(f"  {target:3s}  val_MAE={val_mae:.3f}  test_MAE={test_mae:.3f}  test_RMSE={test_rmse:.3f}  best_iter={best_iter}")

        joblib.dump(model, os.path.join(MODEL_DIR, f"xgb_{target}.pkl"))
        results.append({
            "model": "XGBoost", "target": target,
            "val_MAE": round(val_mae, 4),
            "test_MAE": round(test_mae, 4),
            "test_RMSE": round(test_rmse, 4),
        })

    return results

# -- Step 4: SHAP feature importance --------------------------------------------------

def plot_shap(train, feature_cols):
    print("\n── Feature importance ───────────────────────────────────")
    sample = train[feature_cols].sample(min(2000, len(train)), random_state=42)

    for target in TARGET_COLS:
        model = joblib.load(os.path.join(MODEL_DIR, f"xgb_{target}.pkl"))

        # Use XGBoost native importance (gain) instead of SHAP
        importance = model.get_booster().get_score(importance_type="gain")
        imp_df = (
            pd.DataFrame.from_dict(importance, orient="index", columns=["gain"])
            .rename_axis("feature")
            .reset_index()
            .sort_values("gain", ascending=True)
            .tail(12)
        )

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(imp_df["feature"], imp_df["gain"], color="#5B4FC9")
        ax.set_xlabel("Gain")
        ax.set_title(f"Feature importance (gain) — {target}", fontsize=12)
        plt.tight_layout()
        path = os.path.join(RESULT_DIR, f"shap_{target}.png")
        plt.savefig(path, dpi=120)
        plt.close()
        print(f"  Saved {path}")

# -- Step 5: Naive baseline (predict season avg) --------------------------------------

def naive_baseline(val, test, feature_cols):
    """
    Sanity check: predicting the player's season-to-date average
    Any model worse than this is not useful
    """
    print("\n── Naive baseline (season avg) ──────────────────────────")
    results = []
    for target in TARGET_COLS:
        avg_col = f"{target}_SEASON_AVG"
        if avg_col not in val.columns:
            continue
        for split_name, split_df in [("val",val), ("test", test)]:
            pred = split_df[avg_col].fillna(split_df[target].mean())
            mae = mean_absolute_error(split_df[target], pred)
            print(f" {target:3s} {split_name}_MAE={mae:.3f}")
            results.append({"model": "Naive", "target": target,
                            "split": split_name, "MAE": round(mae, 4)})

        return results

# -- Step 6: Save eval summary ----------------------------------------------------------

def save_eval(ridge_results, xgb_results):
    all_results = ridge_results + xgb_results
    df = pd.DataFrame(all_results)
    df.to_csv(os.path.join(RESULT_DIR, "eval_summary.csv"), index=False)
    print("\n── Eval summary ─────────────────────────────────────────")
    print(df.to_string(index=False))
    return df

# -- Step 7: Prediction function (for live use in Week 3+) ------------------------------

def predict_player_game(player_row: dict, model_type: str = "xgb") -> dict:
    """
    Given a dict of feature values for one player-game. return
    predicted PTS, REB, AST using the saved models

    Example:
         row = {
            "PTS_ROLL5": 22.4, "REB_ROLL5": 5.1, "AST_ROLL5": 6.8,
            "MIN": 34, "OPP_DRTG": 112.3, "OPP_PACE": 99.1,
            "IS_HOME": 1, "IS_B2B": 0, "DAYS_REST": 2,
            ... (all FEATURE_COLS)
        }
        predictions = predict_player_game(row, model_type="xgb")
    """
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    feature_cols = [c for c in FEATURE_COLS if c in player_row]
    row_df = pd.DataFrame([player_row])[feature_cols].fillna(0)

    predictions = {}
    for target in TARGET_COLS:
        model_path = f"models/{model_type}_{target}.pk1"
        if not os.path.exists(model_path):
            predictions[target] = None
            continue
        model = joblib.load(model_path)
        if model_type == "ridge":
            X = scaler.transform(row_df)
        else:
            X = row_df.values
        predictions[target] = round(float(model.predict(X)[0]), 2)

    return predictions

# -- Main ---------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("NBA Prop Model — Week 2: Regression Modeling")
    print("=" * 60)

    print("\n[1/5] Loading and splitting data...")
    df, train, val, test, feature_cols = load_and_split("player_features.csv")

    print("\n[2/5] Naive baseline...")
    naive_baseline(val, test, feature_cols)

    print("\n[3/5] Training Ridge...")
    ridge_results = train_ridge(train, val, test, feature_cols)

    print("\n[4/5] Training XGBoost...")
    xgb_results = train_xgboost(train, val, test, feature_cols)

    print("\n[5/5] SHAP plots + eval summary...")
    plot_shap(train, feature_cols)
    eval_df = save_eval(ridge_results, xgb_results)

    print("\n── Week 2 complete. Files saved ─────────────────────────")
    print("  models/ridge_{PTS,REB,AST}.pkl")
    print("  models/xgb_{PTS,REB,AST}.pkl")
    print("  models/scaler.pkl")
    print("  results/eval_summary.csv")
    print("  results/shap_{PTS,REB,AST}.png")
    print("\n── Week 3 next: classification (over/under) + real lines")



























