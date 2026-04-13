"""
NBA Player Prop Model - Week 3
Classification + Betting Edge + Kelly Criterion
===============================================
Loads player_features.csv and trained XGBoost regression models,
builds over/under classifiers, calibrates probabilities, calculates
edge vs sportsbook implied probability, and sizes bets via Kelly criterion

Install:
    pip install lightgbm scikit-learn pandas numpy joblib matplotlib

Output:
    models/lgbm_{target}.pkl           — trained LightGBM classifiers
    models/calibrator_{target}.pkl     — isotonic calibrators
    results/calibration_{target}.png   — calibration curve plots
    results/betting_summary.csv        — all test bets with edge + Kelly stake
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import warnings
from xml.sax.handler import all_features

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
from Scripts.pywin32_postinstall import verbose
from matplotlib.style.core import available

from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import(
    log_loss, brier_score_loss, roc_auc_score, accuracy_score
)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

#  Config -

TARGET_COLS = ["PTS", "REB", "AST"]

# Same feature set as Week 2 (regression features) plus XGBoost predictions
# which we'll add as features for the classifier
BASE_FEATURES = [
    "PTS_ROLL3", "PTS_ROLL5", "PTS_ROLL10",
    "REB_ROLL3", "REB_ROLL5", "REB_ROLL10",
    "AST_ROLL3", "AST_ROLL5", "AST_ROLL10",
    "PTS_SEASON_AVG", "REB_SEASON_AVG", "AST_SEASON_AVG",
    "MIN", "OPP_DRTG", "OPP_PACE",
    "IS_HOME", "IS_B2B", "DAYS_REST",
]

TRAIN_END = "2023-04-10"
VAL_END = "2023-12-31"

# Kelly fraction - full Kelly is aggressive; 0.25 = quarter Kelly (recommended)
KELLY_FRACTION = 0.25

# Minimum predicted probability to consider betting
MIN_PROB = 0.53

#  Step 1: Load data + add regression predictions as features -

def load_path(path: str = "player_features.csv"):
    df = pd.read_csv(path, parse_dates=["GAME_DATE"])
    df = df.sort_values("GAME_DATE").reset_index(drop=True)

    available = [c for c in BASE_FEATURES if c in df.columns]
    missing = [c for c in BASE_FEATURES if c not in df.columns]
    if missing:
        print(f" Skipping missing base features: {missing}")

    # Add XGBoost regression predictions as classifier features
    # These encode "how many points does the model think theyll score"
    # which is highly informative for over/under
    xgb_pred_cols = []
    for target in TARGET_COLS:
        model_path = os.path.join(MODEL_DIR, f"xgb_{target}.pkl")
        if os.path.exists(model_path):
            model = joblib.load(model_path)
            col = f"{target}_XGB_PRED"
            feat_df = df[available].fillna(0)
            df[col] = model.predict(feat_df[available].values)
            xgb_pred_cols.append(col)
            print(f" Added {col} as classifier feature")

    all_features = available + xgb_pred_cols

    # Drop rows missing targets or features
    over_cols = [f"{t}_OVER" for t in TARGET_COLS]
    line_cols = [f"{t}_LINE" for t in TARGET_COLS]
    drop_cols = over_cols + line_cols + all_features
    df = df.dropna(subset=[c for c in drop_cols if c in df.columns])

    train = df[df["GAME_DATE"] <= TRAIN_END].copy()
    val = df[(df["GAME_DATE"] > TRAIN_END) & (df["GAME_DATE"] <= VAL_END)].copy()
    test = df[df["GAME_DATE"] > VAL_END].copy()

    print(f" Train: {len(train):,} Val: {len(val):,} Test: {len(test):,}")
    return df, train, val, test, all_features

#  Step 2: Logistic regression baseline 

def train_logistic(train, val, test, feature_cols):
    print("\n Logistic Regression (baseline) ")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[feature_cols].fillna(0))
    X_val = scaler.transform(val[feature_cols].fillna(0))
    X_test = scaler.transform(test[feature_cols].fillna(0))

    results = []
    for target in TARGET_COLS:
        over_col = f"{target}_OVER"
        if over_col not in train.columns:
            continue

        y_train = train[over_col].values
        y_val = val[over_col].values
        y_test = test[over_col].values

        model = LogisticRegression(C=0.1, max_iter=1000, random_state=42)
        model.fit(X_train, y_train)

        for split_name, X, y in [("val", X_val, y_val), ("test", X_test, y_test)]:
            prob = model.predict_proba(X)[:, 1]
            acc = accuracy_score(y, (prob >= 0.5).astype(int))
            auc = roc_auc_score(y, prob)
            brier = brier_score_loss(y, prob)
            if split_name == "test":
                print(f"  {target:3s}  acc={acc:.3f}  AUC={auc:.3f}  brier={brier:.4f}")
            results.append({"model": "LogReg", "target": target,
                            "split": split_name, "acc": acc, "AUC": auc, "brier": brier})
    return results

#  Step 3: LightGBM + isotonic calibration 

def train_lgbm(train, val, test, feature_cols):
    print("\n LightGBM + Calibration ")
    results = []

    X_train = train[feature_cols].fillna(0).values
    X_val = val[feature_cols].fillna(0).values
    X_test = test[feature_cols].fillna(0).values

    for target in TARGET_COLS:
        over_col = f"{target}_OVER"
        if over_col not in train.columns:
            continue

        y_train = train[over_col].values
        y_val = val[over_col].values
        y_test = test[over_col].values

        #  Train LightGBM 
        model = lgb.LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=5,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=20,
            reg_lambda=2.0,
            random_state=42,
            verbose=-1,
        )
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(30, verbose=False),
                       lgb.log_evaluation(period=-1)],
        )

        raw_prob_val = model.predict_proba(X_val)[:, 1]
        raw_prob_test = model.predict_proba(X_test)[:, 1]

        #  Isotonic calibration on val set -
        from sklearn.isotonic import IsotonicRegression
        calibrator = IsotonicRegression(out_of_bounds="clip")
        calibrator.fit(raw_prob_val, y_val)

        cal_prob_test = calibrator.transform(raw_prob_test)

        #  Evaluate 
        acc_raw = accuracy_score(y_test, (raw_prob_test >= 0.5).astype(int))
        acc_cal = accuracy_score(y_test, (cal_prob_test >= 0.5).astype(int))
        auc = roc_auc_score(y_test, cal_prob_test)
        brier = brier_score_loss(y_test, cal_prob_test)

        print(f"  {target:3s}  acc_raw={acc_raw:.3f}  acc_cal={acc_cal:.3f}  "
              f"AUC={auc:.3f}  brier={brier:.4f}  "
              f"best_iter={model.best_iteration_}")

        # Save model and calibrator
        joblib.dump(model,     os.path.join(MODEL_DIR, f"lgbm_{target}.pkl"))
        joblib.dump(calibrator, os.path.join(MODEL_DIR, f"calibrator_{target}.pkl"))

        results.append({
            "model": "LightGBM", "target": target,
            "acc_raw": round(acc_raw, 4), "acc_cal": round(acc_cal, 4),
            "AUC": round(auc, 4), "brier": round(brier, 4),
        })

    return results

#  Step 4: Calibration curves -

def plot_calibration_curves(train, val, test, feature_cols):
    print("\n Calibration curves ")
    X_val = val[feature_cols].fillna(0).values
    X_test = test[feature_cols].fillna(0).values

    for target in TARGET_COLS:
        over_col = f"{target}_OVER"
        if over_col not in test.columns:
            continue

        y_test = test[over_col].values

        lgbm_path = os.path.join(MODEL_DIR, f"lgbm_{target}.pkl")
        cal_path = os.path.join(MODEL_DIR, f"calibrator_{target}.pkl")
        if not os.path.exists(lgbm_path):
            continue

        model = joblib.load(lgbm_path)
        calibrator = joblib.load(cal_path)

        raw_prob = model.predict_proba(X_test)[:, 1]
        cal_prob = calibrator.transform(raw_prob)

        fig, ax = plt.subplots(figsize=(6,5))

        # Perfect calibration line
        ax.plot([0, 1], [0, 1], "k", alpha=0.4, label="Perfect")

        # Raw LightGBM
        frac_pos_raw, mean_pred_raw = calibration_curve(y_test, raw_prob, n_bins=10)
        ax.plot(mean_pred_raw, frac_pos_raw, "o-", color="#5B4FC9",
                label = "LightGBM (raw)", linewidth=1.5)

        # Calibrated
        frac_pos_cal, mean_pred_cal = calibration_curve(y_test, cal_prob, n_bins=10)
        ax.plot(mean_pred_cal, frac_pos_cal, "s-", color="#E8593C",
                label="LightGBM (calibrated)", linewidth=1.5)

        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Fraction of positives")
        ax.set_title(f"Calibration curve — {target} OVER")
        ax.legend(fontsize=9)
        plt.tight_layout()

        path = os.path.join(RESULT_DIR, f"calibration_{target}.png")
        plt.savefig(path, dpi=120)
        plt.close()
        print(f"  Saved {path}")


# - Step 5: Edge calculation 

def american_to_implied(odds: float) -> float:
    """Convert American odds to implied probability (with vig)"""
    if odds > 0:
        return 100 / (odds + 100)
    else:
        return abs(odds) / (abs(odds) + 100)

def calculate_edge(model_prob: float, implied_prob: float) -> float:
    """Edge = model probability minus bookmaker implied probability"""
    return model_prob - implied_prob

def kelly_stake(edge: float, odds: float, fraction: float = KELLY_FRACTION) -> float:
    """
    Kelly criterion bet size as fraction of bankroll
    f* = (bp - q) / b  where b = decimal odds - 1, p = win prob, q = 1 - p
    Multiplied by KELLY_FRACTION for safety
    """
    if odds > 0:
        b = odds / 100
    else:
        b = 100 / abs(odds)

    p = edge + american_to_implied(odds) # model prob
    q = 1 - p
    f = (b*p-q) / b
    return max(0.0, round(f * fraction, 4))


#  Step 6: Generate bet recommendations 

def generate_bets(test, feature_cols,
                  default_over_odds: float = -110,
                  default_under_odds: float = -110) -> pd.DataFrame:
    """
     For each player-game in the test set, compute:
      - model probability of going OVER
      - implied probability from the line
      - edge
      - Kelly stake
      - recommendation (OVER / UNDER / PASS)

    In production you'd replace default_over_odds/default_under_odds with
    real scraped lines per player per game.
    """
    MIN_EDGE = 0.03
    MIN_PROB = 0.53
    KELLY_FRACTION = 0.25

    print("\n-- Generating bet recommendations ----")
    X_test = test[feature_cols].fillna(0).values

    records = []
    for target in TARGET_COLS:
        over_col = f"{target}_OVER"
        line_col = f"{target}_LINE"

        lgbm_path = os.path.join(MODEL_DIR, f"lgbm_{target}.pkl")
        cal_path = os.path.join(MODEL_DIR, f"calibrator_{target}.pkl")
        if not os.path.exists(lgbm_path):
            continue

        model = joblib.load(lgbm_path)
        calibrator = joblib.load(cal_path)

        raw_prob = model.predict_proba(X_test)[:, 1]
        cal_prob = calibrator.transform(raw_prob)

        implied_over = american_to_implied(default_over_odds)
        implied_under = american_to_implied(default_under_odds)

        for i, row in enumerate(test.itertuples()):
            p_over = cal_prob[i]
            p_under = 1 - p_over

            edge_over = calculate_edge(p_over, implied_over)
            edge_under = calculate_edge(p_under, implied_under)

            # Pick best side
            if edge_over >= MIN_EDGE and p_over >= MIN_PROB:
                side = "OVER"
                edge = edge_over
                stake = kelly_stake(edge_over, default_over_odds)
                model_prob = p_over
            elif edge_under >= MIN_EDGE and p_under >= MIN_PROB:
                side = "UNDER"
                edge = edge_under
                stake = kelly_stake(edge_under, default_under_odds)
                model_prob = p_under
            else:
                side = "PASS"
                edge = max(edge_over, edge_under)
                stake = 0.0
                model_prob = p_over

            actual = getattr(row, over_col, None) if over_col.replace("_", "") in dir(row) else None

            records.append({
                "GAME_DATE": row.GAME_DATE,
                "PLAYER_NAME": row.PLAYER_NAME,
                "TARGET": target,
                "LINE": round(getattr(row, line_col, 0), 1) if line_col in test.columns else None,
                "MODEL_PROB": round(model_prob, 4),
                "IMPLIED_PROB": round(implied_over, 4),
                "EDGE": round(edge, 4),
                "SIDE": side,
                "KELLY_STAKE": stake,
                "ACTUAL_OVER": getattr(row, over_col, None),
            })

        bets_df = pd.DataFrame(records)

        # Summary stats
        actionable = bets_df[bets_df["SIDE"] != "PASS"]
        total_bets = len(actionable)
        if total_bets > 0 and "ACTUAL_OVER" in actionable.columns:
            correct = actionable.apply(
                lambda r: (r["SIDE"] == "OVER" and r["ACTUAL_OVER"] == 1) or
                          (r["SIDE"] == "UNDER" and r["ACTUAL_OVER"] == 0), axis=1
            )
            win_rate = correct.mean()
            avg_edge = actionable["EDGE"].mean()
            avg_stake = actionable["KELLY_STAKE"].mean()
            print(f"  Total actionable bets: {total_bets:,}")
            print(f"  Win rate:  {win_rate:.1%}")
            print(f"  Avg edge:  {avg_edge:.1%}")
            print(f"  Avg Kelly stake: {avg_stake:.2%} of bankroll")

            # Per-target breakdown
            print("\n  Per-target breakdown:")
            for target in TARGET_COLS:
                t_bets = actionable[actionable["TARGET"] == target]
                if len(t_bets) == 0:
                    continue
                t_correct = t_bets.apply(
                    lambda r: (r["SIDE"] == "OVER" and r["ACTUAL_OVER"] == 1) or
                              (r["SIDE"] == "UNDER" and r["ACTUAL_OVER"] == 0), axis=1
                )
                print(f"    {target:3s}  bets={len(t_bets):,}  "
                      f"win%={t_correct.mean():.1%}  "
                      f"avg_edge={t_bets['EDGE'].mean():.1%}")

        path = os.path.join(RESULT_DIR, "betting_summary.csv")
        bets_df.to_csv(path, index=False)
        print(f"\n  Full bet log saved -> {path}")
        return bets_df


#  Step 7: Simulated P&L 

def simulate_pnl(bets_df: pd.DataFrame,
                 bankroll: float = 10000.0,
                 odds: float = -110) -> None:
    """
    Simulate bankroll growth over the test period using Kelly stakes.
    Assumes flat odds of -110 on all bets.
    """
    actionable = bets_df[bets_df["SIDE"] != "PASS"].copy()
    actionable = actionable.sort_values("GAME_DATE").reset_index(drop=True)

    if len(actionable) == 0 or "ACTUAL_OVER" not in actionable.columns:
        return

    b = 100 / abs(odds)  # decimal profit per unit staked at -110
    bankroll_history = [bankroll]
    current = bankroll

    for _, row in actionable.iterrows():
        stake_frac = row["KELLY_STAKE"]
        stake_amt = current * stake_frac
        won = (row["SIDE"] == "OVER" and row["ACTUAL_OVER"] == 1) or \
              (row["SIDE"] == "UNDER" and row["ACTUAL_OVER"] == 0)
        current += stake_amt * b if won else -stake_amt
        current = max(current, 0)
        bankroll_history.append(current)

    final = bankroll_history[-1]
    roi = (final - bankroll) / bankroll
    print(f"\n Simulated P&L (quarter Kelly, -110 odds) ")
    print(f"  Starting bankroll: ${bankroll:,.0f}")
    print(f"  Final bankroll:    ${final:,.0f}")
    print(f"  ROI:               {roi:+.1%}")
    print(f"  Total bets placed: {len(actionable):,}")

    # Plot
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(bankroll_history, color="#5B4FC9", linewidth=1.2)
    ax.axhline(bankroll, color="gray", linestyle="", alpha=0.5, linewidth=0.8)
    ax.set_xlabel("Bet number")
    ax.set_ylabel("Bankroll ($)")
    ax.set_title("Simulated bankroll — quarter Kelly, test set")
    plt.tight_layout()
    path = os.path.join(RESULT_DIR, "pnl_simulation.png")
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"  P&L chart saved -> {path}")


#  Main 

if __name__ == "__main__":
    print("=" * 60)
    print("NBA Prop Model — Week 3: Classification + Betting Edge")
    print("=" * 60)

    print("\n[1/5] Loading data + adding regression predictions...")
    df, train, val, test, feature_cols = load_path("player_features.csv")

    print("\n[2/5] Logistic regression baseline...")
    logreg_results = train_logistic(train, val, test, feature_cols)

    print("\n[3/5] LightGBM + calibration...")
    lgbm_results = train_lgbm(train, val, test, feature_cols)

    print("\n[4/5] Calibration curves...")
    plot_calibration_curves(train, val, test, feature_cols)

    print("\n[5/5] Bet recommendations + P&L simulation...")
    bets_df = generate_bets(test, feature_cols)
    simulate_pnl(bets_df)

    print("\n Week 3 complete ")
    print("  models/lgbm_{PTS,REB,AST}.pkl")
    print("  models/calibrator_{PTS,REB,AST}.pkl")
    print("  results/calibration_{PTS,REB,AST}.png")
    print("  results/betting_summary.csv")
    print("  results/pnl_simulation.png")
    print("\n Week 4 next: backtesting + real sportsbook line scraping")






















