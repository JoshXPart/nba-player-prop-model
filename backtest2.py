"""
NBA Player Prop Model -- Week 5
Honest Backtest + Live Daily Card
===================================
Fixes all Week 4 issues:
  - Uses lagged {TARGET}_LINE from player_features.csv for backtest
    (built from prior-game rolling median -- no lookahead)
  - Pulls today's real upcoming lines from Odds API free tier
  - Filters to rotation players (MIN >= 15) only
  - Clips calibrator output to [0.05, 0.95]
  - Fixes REB/AST target loop bug
  - Clean readable daily card output

Install:
    pip install requests pandas numpy joblib matplotlib seaborn tabulate

Output:
    results/honest_backtest.csv       -- per-bet audit trail (lagged lines)
    results/honest_pnl.png            -- real bankroll curve
    results/honest_edge_analysis.csv  -- edge by situation
    results/daily_card_{date}.csv     -- today's actionable bets
    results/daily_card_{date}.txt     -- human-readable bet card
"""

import os
import sys
import json
import time
import warnings
import requests
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from datetime import datetime, date
from tabulate import tabulate

warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "encoding") and sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR  = os.path.join(BASE_DIR, "models")
RESULT_DIR = os.path.join(BASE_DIR, "results")
DATA_DIR   = os.path.join(BASE_DIR, "data")
for d in [MODEL_DIR, RESULT_DIR, DATA_DIR]:
    os.makedirs(d, exist_ok=True)

# =============================================================================
# CONFIG
# =============================================================================
ODDS_API_KEY = "c215a450caab3a09b2cae6dde8d0758f"
TARGET_COLS     = ["PTS", "REB", "AST"]
KELLY_FRACTION  = 0.25
MIN_EDGE        = 0.03
MIN_PROB        = 0.53
MAX_KELLY_STAKE = 0.05
MIN_MINUTES     = 15       # ignore players averaging under 15 MIN
PROB_CLIP_LOW   = 0.05     # prevent calibrator extremes
PROB_CLIP_HIGH  = 0.95
STARTING_BANKROLL = 10_000

BASE_FEATURES = [
    "PTS_ROLL3", "PTS_ROLL5", "PTS_ROLL10",
    "REB_ROLL3", "REB_ROLL5", "REB_ROLL10",
    "AST_ROLL3", "AST_ROLL5", "AST_ROLL10",
    "PTS_SEASON_AVG", "REB_SEASON_AVG", "AST_SEASON_AVG",
    "MIN", "OPP_DRTG", "OPP_PACE",
    "IS_HOME", "IS_B2B", "DAYS_REST",
]

PROP_MARKETS = {
    "PTS": "player_points",
    "REB": "player_rebounds",
    "AST": "player_assists",
}

# =============================================================================
# HELPERS
# =============================================================================

def american_to_implied(odds: float) -> float:
    if odds > 0:
        return 100 / (odds + 100)
    return abs(odds) / (abs(odds) + 100)


def kelly_stake(model_prob: float, odds: float) -> float:
    b = (odds / 100) if odds > 0 else (100 / abs(odds))
    q = 1 - model_prob
    f = (b * model_prob - q) / b
    return min(max(0.0, round(f * KELLY_FRACTION, 4)), MAX_KELLY_STAKE)


def load_models() -> dict:
    """Load all XGB regression + LightGBM + calibrator models."""
    models = {}
    for target in TARGET_COLS:
        models[f"xgb_{target}"]  = joblib.load(os.path.join(MODEL_DIR, f"xgb_{target}.pkl"))
        models[f"lgbm_{target}"] = joblib.load(os.path.join(MODEL_DIR, f"lgbm_{target}.pkl"))
        models[f"cal_{target}"]  = joblib.load(os.path.join(MODEL_DIR, f"calibrator_{target}.pkl"))
    print(f"  Loaded {len(models)} model objects")
    return models


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """Return feature matrix and feature column list."""
    available = [c for c in BASE_FEATURES if c in df.columns]
    missing   = [c for c in BASE_FEATURES if c not in df.columns]
    if missing:
        print(f"  Missing base features (will fill 0): {missing}")
        for c in missing:
            df[c] = 0.0
        available = BASE_FEATURES.copy()
    return df, available


def predict_proba(df: pd.DataFrame, available: list, models: dict, target: str) -> np.ndarray:
    """
    Predict calibrated P(over) for a target.
    Adds all 3 XGB predictions to match the 21-feature input LightGBM was trained on.
    """
    base_feats = available[:18]
    df = df.copy()

    # Add all three XGB predictions (must match Week 3 training input exactly)
    for t in TARGET_COLS:
        col = f"{t}_XGB_PRED"
        df[col] = models[f"xgb_{t}"].predict(df[base_feats].fillna(0).values)

    all_feats = base_feats + [f"{t}_XGB_PRED" for t in TARGET_COLS]
    raw_prob  = models[f"lgbm_{target}"].predict_proba(df[all_feats].fillna(0).values)[:, 1]
    cal_prob  = models[f"cal_{target}"].transform(raw_prob)
    cal_prob  = np.clip(cal_prob, PROB_CLIP_LOW, PROB_CLIP_HIGH)
    return cal_prob


# =============================================================================
# STEP 1: HONEST BACKTEST using lagged lines from player_features.csv
# =============================================================================

def run_honest_backtest(features_path: str = "player_features.csv") -> pd.DataFrame:
    """
    Backtest using {TARGET}_LINE columns which were built in Week 1
    from each player's lagged rolling 10-game median. These are genuinely
    out-of-sample lines (no lookahead) so win rate here is meaningful.

    Limitation: these are model-derived lines, not real sportsbook lines.
    The true test is live betting vs real books. But this gives an honest
    lower-bound estimate of model quality.
    """
    print("\n-- Honest backtest (lagged rolling median lines) --")
    feat = pd.read_csv(features_path, parse_dates=["GAME_DATE"])
    feat = feat.sort_values("GAME_DATE").reset_index(drop=True)

    # Rotation players only
    feat = feat[feat["MIN"] >= MIN_MINUTES].copy()
    print(f"  After MIN >= {MIN_MINUTES} filter: {len(feat):,} rows, "
          f"{feat['PLAYER_ID'].nunique():,} players")

    # Test period only (no training data)
    test = feat[feat["GAME_DATE"] > "2023-12-31"].copy()
    print(f"  Test period: {len(test):,} rows")

    feat_df, available = build_features(test)
    models = load_models()

    records = []
    for target in TARGET_COLS:
        line_col = f"{target}_LINE"
        over_col = f"{target}_OVER"

        if line_col not in test.columns or over_col not in test.columns:
            print(f"  Skipping {target} -- missing {line_col} or {over_col}")
            continue

        t_df = test.dropna(subset=[line_col, over_col]).copy()
        cal_prob = predict_proba(t_df, available, models, target)

        for i, (_, row) in enumerate(t_df.iterrows()):
            p_over  = cal_prob[i]
            p_under = 1 - p_over

            # Use -110 as default odds (typical prop market)
            over_odds  = -110
            under_odds = -110
            imp_over   = american_to_implied(over_odds)
            imp_under  = american_to_implied(under_odds)

            edge_over  = p_over  - imp_over
            edge_under = p_under - imp_under

            if edge_over >= MIN_EDGE and p_over >= MIN_PROB:
                side  = "OVER"
                edge  = edge_over
                stake = kelly_stake(p_over, over_odds)
            elif edge_under >= MIN_EDGE and p_under >= MIN_PROB:
                side  = "UNDER"
                edge  = edge_under
                stake = kelly_stake(p_under, under_odds)
            else:
                side  = "PASS"
                edge  = max(edge_over, edge_under)
                stake = 0.0

            actual_stat = row[target]
            book_line   = row[line_col]
            actual_over = int(actual_stat > book_line) if pd.notna(actual_stat) and pd.notna(book_line) else None

            if side == "PASS" or actual_over is None:
                correct = None
            elif side == "OVER":
                correct = int(actual_over == 1)
            else:
                correct = int(actual_over == 0)

            records.append({
                "GAME_DATE":   row["GAME_DATE"],
                "PLAYER_NAME": row["PLAYER_NAME"],
                "TARGET":      target,
                "LINE":        round(book_line, 1),
                "ACTUAL_STAT": actual_stat,
                "ACTUAL_OVER": actual_over,
                "MODEL_PROB":  round(float(p_over), 4),
                "IMP_PROB":    round(imp_over, 4),
                "EDGE":        round(edge, 4),
                "SIDE":        side,
                "KELLY_STAKE": stake,
                "CORRECT":     correct,
                "MIN":         row["MIN"],
                "OPP_DRTG":    row.get("OPP_DRTG", None),
                "IS_HOME":     row.get("IS_HOME", None),
                "IS_B2B":      row.get("IS_B2B", None),
            })

    results = pd.DataFrame(records)
    path = os.path.join(RESULT_DIR, "honest_backtest.csv")
    results.to_csv(path, index=False)
    print(f"  Saved {len(results):,} rows -> {path}")
    return results


# =============================================================================
# STEP 2: HONEST P&L SIMULATION
# =============================================================================

def simulate_honest_pnl(results: pd.DataFrame) -> dict:
    actionable = results[(results["SIDE"] != "PASS") & results["CORRECT"].notna()].copy()
    actionable = actionable.sort_values("GAME_DATE").reset_index(drop=True)

    if len(actionable) == 0:
        print("  No actionable bets")
        return {}

    bankroll = STARTING_BANKROLL
    history  = [bankroll]

    for _, row in actionable.iterrows():
        stake_amt = bankroll * row["KELLY_STAKE"]
        odds = -110
        b = 100 / abs(odds)
        if row["CORRECT"] == 1:
            bankroll += stake_amt * b
        else:
            bankroll -= stake_amt
        bankroll = max(bankroll, 1.0)
        history.append(bankroll)

    final    = history[-1]
    roi      = (final - STARTING_BANKROLL) / STARTING_BANKROLL
    win_rate = actionable["CORRECT"].mean()
    n_bets   = len(actionable)

    print(f"\n-- Honest P&L (lagged lines, quarter Kelly) --")
    print(f"  Starting bankroll: ${STARTING_BANKROLL:>10,.2f}")
    print(f"  Final bankroll:    ${final:>10,.2f}")
    print(f"  ROI:               {roi:>+.1%}")
    print(f"  Total bets:        {n_bets:,}")
    print(f"  Win rate:          {win_rate:.1%}  (breakeven at -110: 52.4%)")
    print(f"  Avg edge:          {actionable['EDGE'].mean():.1%}")
    print(f"  Avg Kelly stake:   {actionable['KELLY_STAKE'].mean():.2%}")

    print(f"\n  Per-target:")
    for target in TARGET_COLS:
        t = actionable[actionable["TARGET"] == target]
        if len(t) == 0:
            continue
        wr = t["CORRECT"].mean()
        flag = " <-- edge" if wr > 0.54 else ""
        print(f"    {target:3s}  bets={len(t):,}  win%={wr:.1%}  "
              f"edge={t['EDGE'].mean():.1%}{flag}")

    # Plot -- linear scale since values are realistic now
    fig, axes = plt.subplots(2, 1, figsize=(12, 7),
                             gridspec_kw={"height_ratios": [3, 1]})

    # Bankroll curve
    ax = axes[0]
    ax.plot(history, color="#5B4FC9", linewidth=1.0)
    ax.axhline(STARTING_BANKROLL, color="gray", linestyle="--",
               linewidth=0.8, alpha=0.5)
    ax.fill_between(range(len(history)), STARTING_BANKROLL, history,
                    alpha=0.1, color="#5B4FC9")
    ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    ax.set_ylabel("Bankroll ($)")
    ax.set_title(f"Honest backtest P&L -- {n_bets:,} bets -- "
                 f"Win rate {win_rate:.1%} -- ROI {roi:+.1%}")

    # Rolling win rate
    ax2 = axes[1]
    roll_wr = actionable["CORRECT"].rolling(100, min_periods=20).mean()
    ax2.plot(roll_wr.values, color="#E8593C", linewidth=1.0)
    ax2.axhline(0.524, color="gray", linestyle="--", linewidth=0.8, alpha=0.5,
                label="Breakeven (52.4%)")
    ax2.set_ylabel("Win rate (100-bet roll)")
    ax2.set_xlabel("Bet number")
    ax2.set_ylim(0.3, 0.8)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax2.legend(fontsize=8)

    plt.tight_layout()
    path = os.path.join(RESULT_DIR, "honest_pnl.png")
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"\n  P&L chart saved -> {path}")

    return {"roi": roi, "win_rate": win_rate, "n_bets": n_bets, "final": final}


# =============================================================================
# STEP 3: HONEST EDGE ANALYSIS
# =============================================================================

def honest_edge_analysis(results: pd.DataFrame) -> pd.DataFrame:
    print("\n-- Edge analysis --")
    actionable = results[
        (results["SIDE"] != "PASS") & results["CORRECT"].notna()
    ].copy()

    if len(actionable) == 0:
        return pd.DataFrame()

    rows = []

    # By target
    for target in TARGET_COLS:
        g = actionable[actionable["TARGET"] == target]
        if len(g) == 0:
            continue
        rows.append({"dim": "target", "value": target,
                     "n": len(g), "win%": g["CORRECT"].mean(),
                     "edge": g["EDGE"].mean()})

    # By minute tier
    actionable["MIN_TIER"] = pd.cut(
        actionable["MIN"],
        bins=[15, 22, 28, 34, 99],
        labels=["bench (15-22)", "role (22-28)", "starter (28-34)", "star (34+)"]
    )
    for tier, g in actionable.groupby("MIN_TIER", observed=True):
        rows.append({"dim": "min_tier", "value": str(tier),
                     "n": len(g), "win%": g["CORRECT"].mean(),
                     "edge": g["EDGE"].mean()})

    # By home/away
    if "IS_HOME" in actionable.columns:
        for val, g in actionable.groupby("IS_HOME"):
            rows.append({"dim": "home_away",
                         "value": "home" if val else "away",
                         "n": len(g), "win%": g["CORRECT"].mean(),
                         "edge": g["EDGE"].mean()})

    # By B2B
    if "IS_B2B" in actionable.columns:
        for val, g in actionable.groupby("IS_B2B"):
            rows.append({"dim": "b2b",
                         "value": "b2b" if val else "rested",
                         "n": len(g), "win%": g["CORRECT"].mean(),
                         "edge": g["EDGE"].mean()})

    # By opp defensive tier
    if "OPP_DRTG" in actionable.columns:
        actionable["DEF_TIER"] = pd.cut(
            actionable["OPP_DRTG"],
            bins=[0, 110, 113, 116, 999],
            labels=["elite D (<110)", "good D (110-113)",
                    "avg D (113-116)", "weak D (116+)"]
        )
        for tier, g in actionable.groupby("DEF_TIER", observed=True):
            rows.append({"dim": "opp_def", "value": str(tier),
                         "n": len(g), "win%": g["CORRECT"].mean(),
                         "edge": g["EDGE"].mean()})

    df = pd.DataFrame(rows)
    df["win%"]  = df["win%"].round(4)
    df["edge"]  = df["edge"].round(4)
    df["beats_breakeven"] = (df["win%"] > 0.524).map({True: "YES", False: "no"})

    print(df.to_string(index=False))

    path = os.path.join(RESULT_DIR, "honest_edge_analysis.csv")
    df.to_csv(path, index=False)
    print(f"\n  Saved -> {path}")

    # Heatmap: win rate by target x min tier
    try:
        pivot = actionable.groupby(
            ["TARGET", "MIN_TIER"], observed=True
        )["CORRECT"].mean().unstack("MIN_TIER")

        if not pivot.empty:
            fig, ax = plt.subplots(figsize=(9, 3))
            sns.heatmap(pivot, annot=True, fmt=".1%",
                        cmap="RdYlGn", center=0.524,
                        vmin=0.40, vmax=0.70,
                        ax=ax, linewidths=0.5)
            ax.set_title("Win rate by target and player tier")
            ax.set_ylabel("")
            plt.tight_layout()
            hmap = os.path.join(RESULT_DIR, "honest_edge_heatmap.png")
            plt.savefig(hmap, dpi=120)
            plt.close()
            print(f"  Heatmap saved -> {hmap}")
    except Exception as e:
        print(f"  Heatmap skipped: {e}")

    return df


# =============================================================================
# STEP 4: LIVE LINES -- pull today's props from Odds API free tier
# =============================================================================

def fetch_todays_lines() -> pd.DataFrame:
    if ODDS_API_KEY == "YOUR_API_KEY_HERE":
        print("  No API key -- skipping live lines")
        return pd.DataFrame()

    records = []

    # Step 1: get today's game event IDs
    events_url = (
        f"https://api.the-odds-api.com/v4/sports/basketball_nba/events"
        f"?apiKey={ODDS_API_KEY}"
    )
    try:
        resp = requests.get(events_url, timeout=10)
        resp.raise_for_status()
        events = resp.json()
        from datetime import timezone
        now = datetime.now(timezone.utc)
        events = [
            e for e in events
            if pd.to_datetime(e["commence_time"], utc=True) < now + pd.Timedelta(hours=24)
        ]
        print(f"  Filtered to {len(events)} events in next 24 hours")
        print(f"  Found {len(events)} NBA events today")
    except Exception as e:
        print(f"  Could not fetch events: {e}")
        return pd.DataFrame()

    if not events:
        print("  No NBA games today")
        return pd.DataFrame()

    # Step 2: fetch player props per event
    for event in events:
        event_id  = event["id"]
        game_time = pd.to_datetime(event["commence_time"]).strftime("%I:%M %p ET")
        game_date = pd.to_datetime(event["commence_time"]).date()

        for target, market in PROP_MARKETS.items():
            url = (
                f"https://api.the-odds-api.com/v4/sports/basketball_nba"
                f"/events/{event_id}/odds"
                f"?apiKey={ODDS_API_KEY}"
                f"&regions=us"
                f"&markets={market}"
                f"&oddsFormat=american"
            )
            try:
                resp = requests.get(url, timeout=10)
                if resp.status_code == 422:
                    continue
                resp.raise_for_status()
                data = resp.json()

                for book in data.get("bookmakers", [])[:1]:
                    for mkt in book.get("markets", []):
                        if mkt["key"] != market:
                            continue
                        for outcome in mkt.get("outcomes", []):
                            records.append({
                                "game_date":   game_date,
                                "game_time":   game_time,
                                "player_name": outcome.get("description", ""),
                                "target":      target,
                                "line":        outcome.get("point"),
                                "side":        outcome["name"],
                                "odds":        outcome["price"],
                                "bookmaker":   book["key"],
                            })
            except Exception as e:
                print(f"  Warning {target} {event_id}: {e}")
            time.sleep(0.3)

    if not records:
        print("  No player prop lines returned")
        return pd.DataFrame()

    df = pd.DataFrame(records)
    print(f"  Fetched {len(df):,} lines for {df['player_name'].nunique()} players")
    return df


# =============================================================================
# STEP 5: DAILY BET CARD
# =============================================================================

def generate_daily_card(
    features_path: str = "player_features.csv",
    live_lines: pd.DataFrame = None,
    report_date: str = None,
) -> pd.DataFrame:
    """
    Generate today's bet card:
      - Rotation players only (MIN >= 15)
      - Probability clipped to [0.05, 0.95]
      - Shows model prob, line, edge, Kelly stake
      - Sorted by edge descending
    """
    if report_date is None:
        report_date = date.today().strftime("%Y-%m-%d")

    feat = pd.read_csv(features_path, parse_dates=["GAME_DATE"])
    feat = feat.sort_values("GAME_DATE").reset_index(drop=True)

    # Rotation filter
    feat = feat[feat["MIN"] >= MIN_MINUTES].copy()

    # Most recent row per player
    latest = feat[feat["GAME_DATE"] > "2023-10-01"].groupby("PLAYER_ID").tail(1).copy()
    latest["NAME_NORM"] = (latest["PLAYER_NAME"].str.lower()
                           .str.replace(r"[^a-z ]", "", regex=True).str.strip())

    feat_df, available = build_features(latest)
    models = load_models()

    # If we have live lines, use real lines; otherwise use lagged model lines
    has_live = live_lines is not None and len(live_lines) > 0

    records = []
    for target in TARGET_COLS:
        cal_prob = predict_proba(latest, available, models, target)

        line_col = f"{target}_LINE"

        # Build live line lookup if available
        live_lookup = {}
        if has_live:
            over_lines = live_lines[
                (live_lines["target"] == target) & (live_lines["side"] == "Over")
            ].copy()
            over_lines["NAME_NORM"] = (
                over_lines["player_name"].str.lower()
                .str.replace(r"[^a-z ]", "", regex=True).str.strip()
            )
            for _, row in over_lines.iterrows():
                live_lookup[row["NAME_NORM"]] = {
                    "line": row["line"],
                    "over_odds": row["odds"],
                    "game_time": row.get("game_time", "TBD"),
                    "bookmaker": row.get("bookmaker", ""),
                }

        # Check overlap between live and feature names
        live_names = set(live_lookup.keys())
        feat_names = set(latest["NAME_NORM"].tolist())
        overlap = live_names & feat_names

        # Try matching on last name + first initial as fallback
        def fuzzy_match(name_norm, lookup):
            if name_norm in lookup:
                return name_norm
            parts = name_norm.split()
            if len(parts) >= 2:
                for key in lookup:
                    key_parts = key.split()
                    if (len(key_parts) >= 2
                            and key_parts[-1] == parts[-1]
                            and key_parts[0][0] == parts[0][0]):
                        return key
            return None


        for i, (_, row) in enumerate(latest.iterrows()):
            p_over  = float(cal_prob[i])
            p_under = 1 - p_over

            name_norm = row["NAME_NORM"]

            # Get line
            matched = fuzzy_match(name_norm, live_lookup)
            if has_live and matched:
                info = live_lookup[matched]
                book_line = info["line"]
                over_odds = info["over_odds"]
                under_odds = -110
                game_time = info.get("game_time", "TBD")
                bookmaker = info.get("bookmaker", "")
                line_src = "LIVE"
            elif line_col in latest.columns and pd.notna(row.get(line_col)):
                book_line = row[line_col]
                over_odds = -110
                under_odds = -110
                game_time = "TBD"
                bookmaker = "model"
                line_src = "LAGGED"
            else:
                continue


            if pd.isna(book_line):
                continue

            imp_over  = american_to_implied(over_odds)
            imp_under = american_to_implied(under_odds)
            edge_over  = p_over  - imp_over
            edge_under = p_under - imp_under

            if edge_over >= MIN_EDGE and p_over >= MIN_PROB:
                side  = "OVER"
                edge  = edge_over
                stake = kelly_stake(p_over, over_odds)
                prob  = p_over
            elif edge_under >= MIN_EDGE and p_under >= MIN_PROB:
                side  = "UNDER"
                edge  = edge_under
                stake = kelly_stake(p_under, under_odds)
                prob  = p_under
            else:
                continue  # no edge, skip

            records.append({
                "PLAYER":      row["PLAYER_NAME"],
                "TEAM":        row.get("TEAM_ABBREVIATION", ""),
                "TARGET":      target,
                "LINE":        round(float(book_line), 1),
                "SIDE":        side,
                "MODEL_PROB":  round(prob, 3),
                "EDGE":        round(edge, 3),
                "KELLY_%":     f"{stake*100:.1f}%",
                "LINE_SRC":    line_src,
                "BOOK":        bookmaker,
                "GAME_TIME":   game_time,
                f"{target}_ROLL5": round(row.get(f"{target}_ROLL5", 0), 1),
                "MIN_AVG":     round(row.get("MIN", 0), 1),
                "OPP_DRTG":   round(row.get("OPP_DRTG", 0), 1),
            })

    if not records:
        print("  No actionable bets found for today")
        return pd.DataFrame()

    card = pd.DataFrame(records)
    # Prioritise LIVE lines -- only show LAGGED if no live lines available
    if "LIVE" in card["LINE_SRC"].values:
        card = card[card["LINE_SRC"] == "LIVE"].copy()
    card = card.sort_values("EDGE", ascending=False).reset_index(drop=True)

    # Save CSV
    csv_path = os.path.join(RESULT_DIR, f"daily_card_{report_date}.csv")
    card.to_csv(csv_path, index=False)

    # Save human-readable text card
    txt_path = os.path.join(RESULT_DIR, f"daily_card_{report_date}.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"NBA PROP BET CARD -- {report_date}\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
        f.write(f"Min edge: {MIN_EDGE:.0%}  |  Min prob: {MIN_PROB:.0%}  |  "
                f"Kelly fraction: {KELLY_FRACTION:.0%}  |  "
                f"Min minutes: {MIN_MINUTES}\n")
        f.write("=" * 80 + "\n\n")

        for target in TARGET_COLS:
            t_card = card[card["TARGET"] == target]
            if len(t_card) == 0:
                continue
            f.write(f"-- {target} ({len(t_card)} bets) --\n")
            display_cols = ["PLAYER", "LINE", "SIDE", "MODEL_PROB",
                            "EDGE", "KELLY_%", f"{target}_ROLL5",
                            "MIN_AVG", "OPP_DRTG", "LINE_SRC"]
            display_cols = [c for c in display_cols if c in t_card.columns]
            f.write(tabulate(t_card[display_cols], headers="keys",
                             tablefmt="simple", showindex=False))
            f.write("\n\n")

    print(f"\n  Daily card: {len(card)} bets across "
          f"{card['PLAYER'].nunique()} players")
    print(f"  Saved -> {csv_path}")
    print(f"  Saved -> {txt_path}")

    # Print top 20 to console
    print(f"\n  Top bets by edge:\n")
    display_cols = ["PLAYER", "TARGET", "LINE", "SIDE",
                    "MODEL_PROB", "EDGE", "KELLY_%", "LINE_SRC"]
    display_cols = [c for c in display_cols if c in card.columns]
    print(tabulate(card[display_cols].head(20), headers="keys",
                   tablefmt="simple", showindex=False))

    return card


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("NBA Prop Model -- Week 5: Honest Backtest + Live Daily Card")
    print("=" * 60)

    print("\n[1/4] Running honest backtest (lagged lines)...")
    results = run_honest_backtest(
        features_path=os.path.join(BASE_DIR, "player_features.csv")
    )

    print("\n[2/4] Honest P&L simulation...")
    pnl = simulate_honest_pnl(results)

    print("\n[3/4] Edge analysis...")
    analysis = honest_edge_analysis(results)

    print("\n[4/4] Daily bet card...")
    live_lines = fetch_todays_lines()
    card = generate_daily_card(
        features_path=os.path.join(BASE_DIR, "player_features.csv"),
        live_lines=live_lines,
    )

    print("\n-- Week 5 complete --")
    print("  results/honest_backtest.csv")
    print("  results/honest_pnl.png")
    print("  results/honest_edge_analysis.csv")
    print("  results/honest_edge_heatmap.png")
    print(f"  results/daily_card_{date.today()}.csv")
    print(f"  results/daily_card_{date.today()}.txt")
    print("\nTo go live:")
    print("  1. Set ODDS_API_KEY at the top of this file")
    print("  2. Run main.py (Week 1) each morning to refresh game logs")
    print("  3. Run this script to generate the daily card")
    print("  4. Retrain models (Week 2+3) monthly as season progresses")