# elo_tuner.py
# Grid-searches ELO hyperparameters (K, lambda, alpha_d, stage_scale)
# Objective: minimize Poisson deviance on held-out test matches
#
# Run this BEFORE elo_rating.py to find the best parameters,
# then paste the best values into elo_rating.py at the top.
# ============================================================

import os
import math
import itertools
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_poisson_deviance

from utils import (
    prior_scoring_rate,
    MATCH_FILE, TUNING_XLSX,
    parse_score, decide_result,
    surprise_factor, decisiveness_factor, stage_weight, apply_decay,
    STAGE_WEIGHTS,
)

warnings.filterwarnings("ignore")

# ============================================================
# Load data
# ============================================================
if not os.path.exists(MATCH_FILE):
    raise FileNotFoundError(f"Match file not found: {MATCH_FILE}")

df = pd.read_excel(MATCH_FILE, sheet_name="matches_1930_2022")
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

id_to_name = {
    **dict(df[["home_team_id", "home_team"]].drop_duplicates().values),
    **dict(df[["away_team_id", "away_team"]].drop_duplicates().values),
}

# ============================================================
# Feature columns (same as poisson_model.py)
# ============================================================
NUMERIC_COLS = [
    "elo_home", "elo_away", "elo_diff",
    "stage_weight",
    "home_restday", "away_restday", "rest_day_diff",
    "home_avg_goal", "away_avg_goal", "avg_goal_diff",
    "pressure_rating", "year",
]
CATEGORICAL_COLS = ["stage"]
TRAIN_FRAC = 0.75

# ============================================================
# Quick Poisson pipeline (fixed alpha=0.1 — fast, good enough for tuning)
# ============================================================
def _quick_pipeline():
    num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("sc",  StandardScaler(with_mean=False))])
    cat_pipe = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                         ("ohe", OneHotEncoder(handle_unknown="ignore"))])
    pre = ColumnTransformer([("num", num_pipe, NUMERIC_COLS),
                              ("cat", cat_pipe, CATEGORICAL_COLS)],
                             remainder="drop", sparse_threshold=0.3)
    return Pipeline([("pre", pre),
                     ("model", PoissonRegressor(alpha=0.1, max_iter=1000))])

# ============================================================
# Core evaluation function
# ============================================================
def evaluate_elo_params(K, lam, alpha_d, stage_scale, base_rating=1500):
    """
    Re-runs the full ELO loop with given params,
    trains Poisson on oldest TRAIN_FRAC of matches,
    returns mean Poisson deviance on the newest (1-TRAIN_FRAC).
    Lower = better.
    """
    all_teams      = set(df["home_team_id"]).union(set(df["away_team_id"]))
    team_rating    = {t: base_rating for t in all_teams}
    team_last_year = {t: None        for t in all_teams}
    team_goals     = {t: 0           for t in all_teams}
    team_games     = {t: 0           for t in all_teams}

    records = []

    for _, row in df.iterrows():
        h_id  = row["home_team_id"]
        a_id  = row["away_team_id"]
        stage = row["Round"]
        year  = row["Date"].year

        h_goals, a_goals = parse_score(row["Score"])
        if h_goals is None:
            continue

        apply_decay(h_id, year, team_rating, team_last_year, base_rating, lam)
        apply_decay(a_id, year, team_rating, team_last_year, base_rating, lam)

        elo_h = team_rating[h_id]
        elo_a = team_rating[a_id]
        iw    = stage_weight(stage, scale=stage_scale)

        rate_h = prior_scoring_rate(h_id, team_goals, team_games)
        rate_a = prior_scoring_rate(a_id, team_goals, team_games)

        result = decide_result(h_goals, a_goals)
        sf     = surprise_factor(elo_h, elo_a, result)
        dec    = decisiveness_factor(h_goals, a_goals, alpha=alpha_d)
        delta  = K * sf * iw * dec

        team_rating[h_id] += delta
        team_rating[a_id] -= delta
        team_last_year[h_id] = year
        team_last_year[a_id] = year
        team_goals[h_id] += h_goals; team_games[h_id] += 1
        team_goals[a_id] += a_goals; team_games[a_id] += 1

        records.append({
            "elo_home":       elo_h,
            "elo_away":       elo_a,
            "elo_diff":       elo_h - elo_a,
            "stage_weight":   iw,
            "home_restday":   row["home_restday"],
            "away_restday":   row["away_restday"],
            "rest_day_diff":  row["home_restday"] - row["away_restday"],
            "home_avg_goal":  rate_h,
            "away_avg_goal":  rate_a,
            "avg_goal_diff":  rate_h - rate_a,
            "pressure_rating":row["pressure_rating"],
            "year":           year,
            "stage":          stage,
            "home_goals":     h_goals,
            "away_goals":     a_goals,
        })

    feat = pd.DataFrame(records)
    n_tr = int(len(feat) * TRAIN_FRAC)
    train, test = feat.iloc[:n_tr], feat.iloc[n_tr:]

    deviances = []
    for target in ["home_goals", "away_goals"]:
        pipe = _quick_pipeline()
        pipe.fit(train[NUMERIC_COLS + CATEGORICAL_COLS],
                 train[target].astype(int))
        yhat = np.clip(
            pipe.predict(test[NUMERIC_COLS + CATEGORICAL_COLS]), 1e-12, None
        )
        deviances.append(mean_poisson_deviance(test[target].astype(int), yhat))

    return float(np.mean(deviances))

# ============================================================
# Parameter grid
# Coarse pass — re-run with FINE_GRID after seeing results
# ============================================================
PARAM_GRID = {
    "K":           [10, 20, 32, 40],
    "lam":         [0.90, 0.95, 0.98, 1.0],
    "alpha_d":     [0.0,  0.05, 0.1,  0.2],
    "stage_scale": [0.5,  1.0,  1.5,  2.0],
}

keys   = list(PARAM_GRID.keys())
combos = list(itertools.product(*PARAM_GRID.values()))
total  = len(combos)

print(f"Grid search: {total} combinations\n")
print(f"{'#':>4}  {'K':>4}  {'lam':>5}  {'alpha_d':>7}  "
      f"{'stage_scale':>11}  {'deviance':>9}")
print("-" * 55)

results = []
for i, combo in enumerate(combos, 1):
    params = dict(zip(keys, combo))
    dev    = evaluate_elo_params(**params)
    results.append({**params, "deviance": dev})
    print(f"{i:>4}  {params['K']:>4}  {params['lam']:>5.2f}  "
          f"{params['alpha_d']:>7.2f}  {params['stage_scale']:>11.1f}  "
          f"{dev:>9.5f}")

# ============================================================
# Report
# ============================================================
results_df = (pd.DataFrame(results)
              .sort_values("deviance")
              .reset_index(drop=True))

print("\n" + "=" * 55)
print("TOP 10 PARAMETER SETS (lowest deviance = best)")
print("=" * 55)
print(results_df.head(10).to_string(index=False))

best = results_df.iloc[0]
print(f"""
BEST PARAMETERS FOUND:
  K            = {best['K']}
  lambda       = {best['lam']}
  alpha_d      = {best['alpha_d']}
  stage_scale  = {best['stage_scale']}
  Deviance     = {best['deviance']:.5f}

→ Paste these into the top of elo_rating.py
""")

# ============================================================
# Save full results
# ============================================================
os.makedirs(os.path.dirname(TUNING_XLSX), exist_ok=True)
results_df.to_excel(TUNING_XLSX, index=False, engine="openpyxl")
print(f"Full results saved to: {TUNING_XLSX}")

# ============================================================
# Fine grid — uncomment after coarse pass, narrow around best values
# ============================================================
# FINE_GRID = {
#     "K":           [28, 30, 32, 34, 36],
#     "lam":         [0.93, 0.95, 0.97],
#     "alpha_d":     [0.08, 0.10, 0.12],
#     "stage_scale": [0.8,  1.0,  1.2],
# }
