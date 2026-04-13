# NBA Player Prop Model

An end-to-end sports betting analytics pipeline that predicts NBA player performance and generates daily bet recommendations with calibrated probabilities and Kelly criterion sizing.

## Overview

The model pulls live NBA game data, engineers predictive features, trains regression and classification models to predict points, rebounds and assists, calibrates output probabilities, and generates a daily bet card against real sportsbook lines.

**Stack:** Python, XGBoost, LightGBM, scikit-learn, nba_api, Odds API

---

## Pipeline

### Week 1 — Data Collection & Feature Engineering (`main.py`)

Pulls 3 seasons of per-game box scores (78,334 rows, 818 players) via `nba_api` and engineers the following features:

- **Rolling averages** over 3, 5, and 10 game windows for PTS, REB, AST (lagged with `.shift(1)` to prevent lookahead)
- **Season-to-date averages** using an expanding window
- **Usage proxy** from field goal attempts, free throw attempts and turnovers
- **Opponent defensive rating and pace** from `LeagueDashTeamStats`
- **Game context** — home/away, back-to-back flag, days of rest
- **Classification targets** — binary OVER/UNDER using lagged rolling median as line

Output: `player_features.csv`

### Week 2 — Regression Modeling (`modeling.py`)

Trains models to predict raw stat values using a temporal train/val/test split (no random shuffling of time series data).

| Model | PTS MAE | REB MAE | AST MAE |
|-------|---------|---------|---------|
| Naive baseline | 4.679 | — | — |
| Ridge regression | 3.974 | 1.683 | 1.275 |
| XGBoost | 3.795 | 1.616 | 1.241 |

XGBoost achieves **19% improvement over naive baseline** on points prediction.

Output: `models/xgb_{PTS,REB,AST}.pkl`, `models/ridge_{PTS,REB,AST}.pkl`, `models/scaler.pkl`

### Week 3 — Classification & Calibration (`LightGBM.py`)

Trains LightGBM classifiers to predict P(player goes OVER their prop line). Uses XGBoost regression predictions as additional features.

| Model | PTS AUC | REB AUC | AST AUC |
|-------|---------|---------|---------|
| Logistic regression | 0.762 | 0.730 | 0.695 |
| LightGBM (raw) | 0.766 | 0.732 | 0.700 |
| LightGBM (calibrated) | 0.766 | 0.732 | 0.700 |

Probabilities are calibrated using isotonic regression on the validation set to ensure predicted probabilities are trustworthy for bet sizing. Brier score of 0.1955 on PTS.

Output: `models/lgbm_{PTS,REB,AST}.pkl`, `models/calibrator_{PTS,REB,AST}.pkl`

### Week 4 — Backtesting (`backtesting.py`)

Walk-forward backtest against synthetic and then real prop lines via the Odds API. Introduces Kelly criterion bet sizing and edge calculation.

**Note on backtest results:** The 67-72% win rates shown in backtest outputs are inflated. The synthetic lines are derived from the same rolling averages the model was trained on, making the prediction task artificially easy. The genuine model quality signal is the AUC of 0.766 and brier score of 0.1955 measured on held-out data.

### Week 5 — Live Daily Card (`backtest2.py`)

Pulls real upcoming sportsbook lines from the Odds API (free tier), matches them to model predictions, and outputs a filtered daily bet card.

Fixes applied in this stage:
- Rotation filter: only players averaging 15+ MIN
- Probability clipping to [0.05, 0.95] to prevent extreme outputs
- Current season filter: only uses recent game history (post-2023-10-01)
- LIVE line priority: lagged lines suppressed when real lines are available

Sample daily card output:
```
PLAYER             TARGET   LINE   SIDE    MODEL_PROB   EDGE    KELLY_%
Jalen Brunson      PTS      26.5   OVER    0.741        0.210   3.8%
Paolo Banchero     PTS      24.5   OVER    0.741        0.210   3.8%
LaMelo Ball        PTS      19.5   UNDER   0.894        0.370   5.0%
Josh Hart          REB       6.5   OVER    0.741        0.210   3.8%
```

---

## Key Concepts

### No-Leakage Feature Engineering

Every rolling and expanding feature uses `.shift(1)` before aggregation. This ensures the model at prediction time only sees data that would genuinely be available before the game — no future information leaks into training.

```python
df[col] = (
    df.groupby(["PLAYER_ID", "SEASON"])[target]
    .transform(lambda x, w=w: x.shift(1).rolling(w, min_periods=max(1, w // 2)).mean())
)
```

### Temporal Train/Val/Test Split

| Split | Period | Rows |
|-------|--------|------|
| Train | 2021-10-29 to 2023-04-09 | 46,294 |
| Val | 2023-11-02 to 2023-12-31 | 7,868 |
| Test | 2024-01-01 to 2024-04-14 | 15,632 |

Time series data is never shuffled randomly — earlier seasons train, later seasons test.

### Probability Calibration

Raw LightGBM output scores are not true probabilities. Isotonic regression is fit on the validation set predictions and used to transform test set outputs. This matters for Kelly sizing — miscalibrated probabilities lead to incorrect bet sizes.

### Kelly Criterion

Bet size as a fraction of bankroll:

```
f* = (b * p - q) / b
```

Where `b` = decimal odds, `p` = model probability, `q` = 1 - p. Quarter Kelly (25% of full Kelly) is used for risk management, with a hard cap of 5% of bankroll per bet.

### Edge Calculation

```
edge = model_probability - implied_probability
```

At -110 odds, implied probability = 52.4%. Only bets with edge > 3% and model probability > 53% are recommended.

---

## Setup

```bash
pip install nba_api pandas numpy scikit-learn xgboost lightgbm shap matplotlib seaborn joblib requests tabulate tqdm
```

Set your Odds API key (free tier from [the-odds-api.com](https://the-odds-api.com)):

```python
# In backtest2.py
ODDS_API_KEY = "your_key_here"
```

### Daily Workflow

```bash
# 1. Refresh game logs each morning
python main.py

# 2. Generate today's bet card
python backtest2.py
```

Output saved to `results/daily_card_{date}.txt`

### Monthly Retraining

```bash
python main.py       # refresh data
python modeling.py   # retrain regression models
python LightGBM.py   # retrain classifiers
python backtest2.py  # generate updated card
```

---

## Project Structure

```
NBA-Player-Prop-Model/
├── main.py                  # Week 1: data collection + feature engineering
├── modeling.py              # Week 2: regression models
├── LightGBM.py              # Week 3: classification + calibration
├── backtesting.py           # Week 4: walk-forward backtest
├── backtest2.py             # Week 5: honest backtest + live daily card
├── data/
│   └── prop_lines.csv       # cached API lines
├── models/
│   ├── xgb_{PTS,REB,AST}.pkl
│   ├── lgbm_{PTS,REB,AST}.pkl
│   ├── calibrator_{PTS,REB,AST}.pkl
│   ├── ridge_{PTS,REB,AST}.pkl
│   └── scaler.pkl
├── results/
│   ├── eval_summary.csv
│   ├── honest_backtest.csv
│   ├── honest_edge_analysis.csv
│   ├── backtest_pnl.png
│   └── daily_card_{date}.txt
└── player_features.csv      # engineered feature dataset
```

---

## Limitations & Next Steps

**Current limitations:**
- Backtest uses model-derived lines, not historical sportsbook lines — win rate is inflated
- No injury or lineup data as features
- Models trained on 2021-24 data only — needs monthly retraining as season progresses
- Single bookmaker per game — no line shopping across books

**Next steps:**
- Track live results for 2-3 weeks to establish real win rate against books
- Add injury reports and projected minutes as features
- Incorporate line movement as a signal (sharp money moving lines is predictive)
- Add multi-book line shopping to find best available odds
- Retrain models monthly with rolling window of recent data