"""
NBA Player Prop Model - Week 1
Data Collection and Feature Engineering
=======================================
Pulls 3 seasons of player game logs via nba_api and engineers
the features needed for PTS/REB/AST regression + classification model

Install:
    pip install nba_api pandas numpy tqdm

Output:
    player_features.csv - one row per player-game, ready for Week 2 modeling
"""

import time
import warnings
import numpy as np
import pandas as pd
from tqdm import tqdm

from nba_api.stats.endpoints import leaguedashteamstats
import inspect
for name, param in inspect.signature(leaguedashteamstats.LeagueDashTeamStats.__init__).parameters.items():
    if name != 'self':
        print(f"{name} = {param.default!r}")

from nba_api.stats.endpoints import (
    playergamelogs,
    leaguedashteamstats,
    leaguedashplayerstats,
)
from nba_api.stats.static import players

warnings.filterwarnings("ignore")

# -- Config ------------------------------------------------------------------

SEASONS = ["2021-22", "2022-23", "2023-24"] # 3 full seasons
MIN_GAMES = 10                             # drop players with <10 GP in a season
ROLL_WINDOWS = [3, 5, 10]                  # rolling avg windows (games)
TARGET_COLS = ["PTS", "REB", "AST"]        # prop targets
API_DELAY = 0.6                            # seconds between requests (rate limit)

# -- Step 1: Pull raw player game logs ----------------------------------------

def fetch_game_logs(seasons: list[str]) -> pd.DataFrame:
    """Download per-player, per-game box scores for each season."""
    frames = []
    for season in tqdm(seasons, desc="Fetching game logs"):
        logs = playergamelogs.PlayerGameLogs(
            season_nullable=season,
            season_type_nullable="Regular Season",
        )
        df = logs.get_data_frames()[0]
        df["SEASON"] = df["SEASON_YEAR"]
        frames.append(df)
        time.sleep(API_DELAY)

    raw = pd.concat(frames, ignore_index=True)

    # Normalize column names
    raw.columns = raw.columns.str.upper()

    # Parse game date
    raw["GAME_DATE"] = pd.to_datetime(raw["GAME_DATE"])

    # Sort chronologically per player
    raw = raw.sort_values(["PLAYER_ID", "GAME_DATE"]).reset_index(drop=True)

    print(f" ->{len(raw):,} player-game rows across {raw['PLAYER_ID'].nunique():,} players")
    return raw

# -- Step 2: Pull opponent defensive ratings -------------------------------------

def fetch_team_defense(seasons: list[str]) -> pd.DataFrame:
    """League-wide team defensive rating and pace per season."""
    frames = []
    for season in tqdm(seasons, desc="Fetching team defense"):
        stats = leaguedashteamstats.LeagueDashTeamStats(
            season=season,
            measure_type_detailed_defense="Advanced",
            per_mode_detailed="PerGame",
        )
        df = stats.get_data_frames()[0]
        df["SEASON"] = season
        frames.append(df)
        time.sleep(API_DELAY)

    defense = pd.concat(frames, ignore_index=True)
    defense.columns = defense.columns.str.upper()

    print(f" -> Defensive ratings for {defense['TEAM_ID'].nunique()} teams")
    return defense

# -- Step 3: --------------------------------------------------------------------

def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for target in TARGET_COLS:
        if target not in df.columns:
            print(f"  WARNING: {target} not in columns, skipping")
            continue
        for w in ROLL_WINDOWS:
            col = f"{target}_ROLL{w}"
            df[col] = (
                df.groupby(["PLAYER_ID", "SEASON"])[target]
                .transform(lambda x, w=w: x.shift(1).rolling(w, min_periods=max(1, w // 2)).mean())
            )
            print(f"  created {col}, nulls: {df[col].isna().sum()}")
    return df

def add_usage_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Approximate usage rate from box score:
        USG% = (FGA + 0.44*FTA + TOV) / (MIN/TEAM_MIN * TEAM_PLAYS)

    Since we dont have full team-level per-game data here, we use a
    simplified box-score proxy that correlates strongly with official USG%
    """
    df = df.copy()

    # Possessions used estimate
    df["POSS_USED"] = df["FGA"] + 0.44 * df["FTA"] + df["TOV"]

    # Minutes share proxy: player MIN / rolling mean of player MIN
    df["MIN_ROLL5"] = (
        df.groupby("PLAYER_ID")["MIN"]
        .transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
    )

    return df

def add_rest_and_context(df: pd.DataFrame) -> pd.DataFrame:
    """
    Days of rest, back-to-back flag, home/away, win/loss
    """
    df = df.copy()

    # Days rest (0 = B2B, 1 = one day, etc)
    df["DAYS_REST"] = (
        df.groupby("PLAYER_ID")["GAME_DATE"]
        .transform(lambda x: x.diff().dt.days.fillna(7))
        .clip(upper=7) # cap at 7+ (treat as fully rested)
    )
    df["IS_B2B"] = (df["DAYS_REST"] == 1).astype(int)

    # Home/Away from MATCHUP string (e.g. "LAL vs. GSW" = home, "LAL @ GSW" = away)
    df["IS_HOME"] = df["MATCHUP"].str.contains("vs\\.").astype(int)

    # Win/Loss encoding
    df["IS_WIN"] = (df["WL"] == "w").astype(int)

    return df

def add_season_averages(df: pd.DataFrame) -> pd.DataFrame:
    """
    Season-to-date averages (expanding window, no leakage).
    Useful as baseline signal
    """
    df = df.copy()

    for target in TARGET_COLS:
        col = f"{target}_SEASON_AVG"
        df[col] = (
            df.groupby(["PLAYER_ID", "SEASON"])[target]
            .transform(lambda x: x.shift(1).expanding().mean())
        )

    return df

def merge_opponent_features(df: pd.DataFrame, defense: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    defense = defense.copy()
    defense.columns = defense.columns.str.upper()

    # Find DEF_RATING and PACE columns
    drtg_col = next((c for c in defense.columns if c == "DEF_RATING"),
                    next((c for c in defense.columns if "DEF_RATING" in c), None))
    pace_col = next((c for c in defense.columns if c == "PACE"),
                    next((c for c in defense.columns if "PACE" in c and c != "E_PACE"), None))

    if drtg_col is None or pace_col is None:
        print(f"  Could not find DEF_RATING/PACE. Available: {defense.columns.tolist()}")
        df["OPP_DRTG"] = 0.0
        df["OPP_PACE"] = 0.0
        return df

    defense = defense.rename(columns={drtg_col: "OPP_DRTG", pace_col: "OPP_PACE"})

    if "TEAM_ID" not in defense.columns:
        print(f"  No TEAM_ID in defense: {defense.columns.tolist()}")
        df["OPP_DRTG"] = 0.0
        df["OPP_PACE"] = 0.0
        return df

    defense = defense[["TEAM_ID", "SEASON", "OPP_DRTG", "OPP_PACE"]].drop_duplicates()
    defense = defense.rename(columns={"TEAM_ID": "DEF_TEAM_ID"})

    df["OPP_ABBREV"] = df["MATCHUP"].str.extract(r"(?:vs\.|@)\s+(\w+)")

    from nba_api.stats.static import teams as nba_teams
    abbrev_map = {t["abbreviation"]: t["id"] for t in nba_teams.get_teams()}
    df["OPP_TEAM_ID"] = df["OPP_ABBREV"].map(abbrev_map)

    df = df.merge(defense, left_on=["OPP_TEAM_ID", "SEASON"],
                  right_on=["DEF_TEAM_ID", "SEASON"], how="left")
    df.drop(columns=["DEF_TEAM_ID"], errors="ignore", inplace=True)

    missing = df["OPP_DRTG"].isna().sum()
    if missing > 0:
        print(f"  {missing} rows missing OPP_DRTG — filling with season median")
        for season in df["SEASON"].unique():
            mask = (df["SEASON"] == season) & df["OPP_DRTG"].isna()
            df.loc[mask, "OPP_DRTG"] = df.loc[df["SEASON"] == season, "OPP_DRTG"].median()
            df.loc[mask, "OPP_PACE"] = df.loc[df["SEASON"] == season, "OPP_PACE"].median()

    print(f"  OPP_DRTG range: {df['OPP_DRTG'].min():.1f} - {df['OPP_DRTG'].max():.1f}")
    return df

# -- Step 4: Classification targets (over/under lines) ------------------------------------

def add_classification_targets(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create binary over/under columns using each players rolling 10-game
    median as dynamic line proxy. In week 3 we replace these with
    actual sportsbook lines
    """
    df = df.copy()

    for target in TARGET_COLS:
        # Dynamic line: rolling 10-game median (lagged)
        line_col = f"{target}_LINE"
        df[line_col] = (
            df.groupby("PLAYER_ID")[target]
            .transform(lambda x: x.shift(1).rolling(10, min_periods=3).median())
        )
        # Binary target: 1 = went OVER the line
        df[f"{target}_OVER"] = (df[target] > df[line_col]).astype(int)

    return df

# -- Step 5: Clean and export ------------------------------------------------------------

def clean_and_export(df: pd.DataFrame, path: str = "player_features.csv") -> pd.DataFrame:
    """
    Drop early-season rows with too many NaNs, filter min games,
    and write to CSV.
    """
    # Drop rows where all rolling features are NaN (first 2-3 games of career)
    roll_cols = [f"{t}_ROLL{w}" for t in TARGET_COLS for w in ROLL_WINDOWS]
    df = df.dropna(subset=roll_cols, how="all")

    # Drop players with very few games (not enough history)
    gp_per_player_season = df.groupby(["PLAYER_ID", "SEASON"])["GAME_DATE"].count()
    valid = gp_per_player_season[gp_per_player_season >= MIN_GAMES].reset_index()
    valid_keys = set(zip(valid["PLAYER_ID"], valid["SEASON"]))
    df = df[df.apply(lambda r: (r["PLAYER_ID"], r["SEASON"]) in valid_keys, axis=1)]

    # Final feature columns to export
    keep_cols = (
        ["PLAYER_ID", "PLAYER_NAME", "SEASON", "GAME_DATE", "GAME_ID",
         "TEAM_ID", "MATCHUP", "IS_HOME", "IS_B2B", "DAYS_REST",
         "MIN", "MIN_SHARE_PROXY", "USG_ROLL5", "OPP_DRTG", "OPP_PACE"]
        + TARGET_COLS
        + roll_cols
        + [f"{t}_SEASON_AVG" for t in TARGET_COLS]
        + [f"{t}_LINE" for t in TARGET_COLS]
        + [f"{t}_OVER" for t in TARGET_COLS]
    )

    # Keep only columns that exist
    keep_cols = [c for c in keep_cols if c in df.columns]
    df = df[keep_cols].copy()

    df.to_csv(path, index=False)
    print(f"\n✅  Saved {len(df):,} rows × {len(df.columns)} columns → {path}")
    print(f"   Players: {df['PLAYER_ID'].nunique():,}")
    print(f"   Seasons: {df['SEASON'].unique().tolist()}")
    print(f"   Date range: {df['GAME_DATE'].min().date()} → {df['GAME_DATE'].max().date()}")

    return df

# -- Step 6: Quick EDA summary ----------------------------------------------

def eda_summary(df: pd.DataFrame) -> None:
    """Print a quick diagnostic of the feature set"""
    print("\n── Feature summary ──────────────────────────────────────")
    print(df[TARGET_COLS + [f"{t}_ROLL5" for t in TARGET_COLS]].describe().round(2).to_string())

    print("\n── Missing values (%) ───────────────────────────────────")
    missing = (df.isna().sum() / len(df) * 100).sort_values(ascending=False)
    print(missing[missing > 0].round(2).to_string())

    print("\n── Over rate by target ──────────────────────────────────")
    for target in TARGET_COLS:
        over_col = f"{target}_OVER"
        if over_col in df.columns:
            rate = df[over_col].mean()
            print(f"  {target}: {rate:.1%} over (should be ~50% if line is calibrated)")

    print("\n── Correlation with PTS (top features) ──────────────────")
    num_df = df.select_dtypes(include=[np.number])
    corr = num_df.corr()["PTS"].drop("PTS").abs().sort_values(ascending=False).head(10)
    print(corr.round(3).to_string())


# -- Main -----------------------------------------------------------------------------------

if __name__ == "__main__":
    print('=' * 60)
    print("NBA Prop Model - Week 1: Data Collection & Feature Engineering")
    print("=" * 60)

    # 1. Raw game logs
    print("\n[1/5] Pulling player game logs...")
    game_logs = fetch_game_logs(SEASONS)

    # 2. Opponent defense
    print("\n[2/5] Pulling team defensive ratings...")
    team_defense = fetch_team_defense(SEASONS)

    # 3. Feature engineering pipeline
    print("\n[3/5] Engineering features...")
    print("  rolling...");
    f1 = add_rolling_features(game_logs)
    print("  usage...");
    f2 = add_usage_features(f1)
    print("  rest...");
    f3 = add_rest_and_context(f2)
    print("  season...");
    f4 = add_season_averages(f3)
    print("  merge...");
    f5 = merge_opponent_features(f4, team_defense)
    print(f"  after merge: {type(f5)}")
    print("  classify...");
    features = add_classification_targets(f5)

    # 4. Clean and export
    print("\n[4/5] Cleaning and exporting...")
    final_df = clean_and_export(features, path="player_features.csv")

    # 5. EDA
    print("\n[5/5] EDA summary...")
    eda_summary(final_df)


    print("\n── Week 1 complete. Next steps ──────────────────────────")
    print("  Week 2: Regression model (Ridge, XGBoost) for PTS/REB/AST")
    print("  Week 3: Classification model (LogReg, LightGBM) for over/under")
    print("  Week 4: Backtesting + Kelly criterion bet sizing")






































