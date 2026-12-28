# elo_rating.py
# Runs the full ELO loop and saves a clean feature CSV for poisson_model.py
# Run this first before poisson_model.py
# ============================================================

import os
import pandas as pd
import numpy as np
from utils import (
    MATCH_FILE, FEATURES_CSV,
    STAGE_WEIGHTS,
    parse_score, decide_result,
    surprise_factor, decisiveness_factor, stage_weight, apply_decay,
    prior_scoring_rate,
)

# ============================================================
# ELO hyperparameters
# Set these to the best values found by elo_tuner.py.
# Defaults are reasonable starting points.
# ============================================================
K            = 20      # update sensitivity
LAMBDA       = 0.98    # yearly decay rate toward base
ALPHA_D      = 0.1     # decisiveness alpha (goal margin weight)
STAGE_SCALE  = 1.0     # stretch/flatten stage weight deviations
BASE_RATING  = 1500    # decay target / initial rating

# ============================================================
# Load and sort data
# ============================================================
if not os.path.exists(MATCH_FILE):
    raise FileNotFoundError(f"Match file not found: {MATCH_FILE}")

df = pd.read_excel(MATCH_FILE, sheet_name="matches_1930_2022")
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

# Build team ID → name lookup
id_to_name = {
    **dict(df[["home_team_id", "home_team"]].drop_duplicates().values),
    **dict(df[["away_team_id", "away_team"]].drop_duplicates().values),
}

# ============================================================
# Initialize ratings
# ============================================================
all_teams      = set(df["home_team_id"]).union(set(df["away_team_id"]))
team_rating    = {t: BASE_RATING for t in all_teams}
team_last_year = {t: None        for t in all_teams}
team_goals     = {t: 0           for t in all_teams}   # goals scored so far
team_games     = {t: 0           for t in all_teams}   # matches played so far

# ============================================================
# ELO loop — snapshot pre-match features, then update
# ============================================================
records = []

for _, row in df.iterrows():
    h_id  = row["home_team_id"]
    a_id  = row["away_team_id"]
    stage = row["Round"]
    year  = row["Date"].year

    h_goals, a_goals = parse_score(row["Score"])
    if h_goals is None:
        continue  # skip malformed rows

    # 1. Decay BEFORE the match (no leakage)
    apply_decay(h_id, year, team_rating, team_last_year, BASE_RATING, LAMBDA)
    apply_decay(a_id, year, team_rating, team_last_year, BASE_RATING, LAMBDA)

    # 2. Snapshot pre-match ELO (this becomes the feature)
    elo_h = team_rating[h_id]
    elo_a = team_rating[a_id]
    iw    = stage_weight(stage, scale=STAGE_SCALE)

    # Snapshot pre-match scoring rates (goals per game before this match)
    rate_h = prior_scoring_rate(h_id, team_goals, team_games)
    rate_a = prior_scoring_rate(a_id, team_goals, team_games)

    # 3. ELO update
    result = decide_result(h_goals, a_goals)
    sf     = surprise_factor(elo_h, elo_a, result)
    dec    = decisiveness_factor(h_goals, a_goals, alpha=ALPHA_D)
    delta  = K * sf * iw * dec

    team_rating[h_id] += delta
    team_rating[a_id] -= delta
    team_last_year[h_id] = year
    team_last_year[a_id] = year
    team_goals[h_id] += h_goals; team_games[h_id] += 1
    team_goals[a_id] += a_goals; team_games[a_id] += 1

    # 4. Record clean features for this match
    records.append({
        # identifiers
        "date":         row["Date"],
        "year":         year,
        "home_team":    id_to_name.get(h_id, str(h_id)),
        "away_team":    id_to_name.get(a_id, str(a_id)),
        "home_team_id": h_id,
        "away_team_id": a_id,
        "stage":        stage,

        # --- targets ---
        "home_goals":   h_goals,
        "away_goals":   a_goals,

        # --- ELO features (pre-match, no leakage) ---
        "elo_home":     elo_h,
        "elo_away":     elo_a,
        "elo_diff":     elo_h - elo_a,   # positive = home team stronger

        # --- match context features ---
        "stage_weight":          iw,
        "home_restday":          row["home_restday"],
        "away_restday":          row["away_restday"],
        "rest_day_diff":         row["home_restday"] - row["away_restday"],
        "home_avg_goal":         rate_h,
        "away_avg_goal":         rate_a,
        "avg_goal_diff":         rate_h - rate_a,
        "pressure_rating":       row["pressure_rating"],
    })

feat_df = pd.DataFrame(records).sort_values("date").reset_index(drop=True)

# ============================================================
# Save feature CSV for poisson_model.py
# ============================================================
os.makedirs(os.path.dirname(FEATURES_CSV), exist_ok=True)
feat_df.to_csv(FEATURES_CSV, index=False)

print(f"ELO loop complete. {len(feat_df)} matches processed.")
print(f"Features saved to: {FEATURES_CSV}")
print(f"\nSample (last 5 matches):")
print(feat_df[["date","home_team","away_team","elo_home","elo_away",
               "home_restday","away_restday","home_avg_goal","away_avg_goal",
               "home_goals","away_goals"]].tail(5).to_string(index=False))

# ============================================================
# Also print final ELO standings
# ============================================================
ratings_df = (
    pd.DataFrame(team_rating.items(), columns=["team_id", "elo"])
    .assign(team_name=lambda x: x["team_id"].map(id_to_name))
    .sort_values("elo", ascending=False)
    .reset_index(drop=True)
)
print(f"\nFinal ELO standings (top 10):")
print(ratings_df.head(10).to_string(index=False))
