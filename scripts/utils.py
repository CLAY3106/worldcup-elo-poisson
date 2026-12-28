# utils.py
# Shared helpers used by elo_rating.py, poisson_model.py, and elo_tuner.py
# ============================================================

import re
import math
import numpy as np
from scipy.stats import poisson
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# -------------------------------------------------------
# Stage weights — deviation from 1.0 scales with importance
# -------------------------------------------------------
STAGE_WEIGHTS = {
    "Final":                1.8,
    "Semi-finals":          1.6,
    "Quarter-finals":       1.4,
    "Round of 16":          1.2,
    "Third-place match":    1.1,
    "Group stage":          1.0,
    "Second group stage":   1.1,
    "First group stage":    1.0,
    "Second round":         1.2,
    "First round":          1.0,
    "Group stage play-off": 1.2,
    "Final stage":          1.6,
}

# -------------------------------------------------------
# File paths — change these once here, not in every script
# -------------------------------------------------------
from pathlib import Path

ROOT             = Path(__file__).resolve().parent.parent
MATCH_FILE       = ROOT / "dataset" / "matches_1930_2022.xlsx"
FEATURES_CSV     = ROOT / "results" / "elo_features.csv"
PREDICTIONS_XLSX = ROOT / "results" / "poisson_predictions.xlsx"
TUNING_XLSX      = ROOT / "results" / "elo_tuning_results.xlsx"

# -------------------------------------------------------
# Feature columns — single source of truth for all scripts
# Both poisson_model.py and elo_tuner.py import from here
# so adding/removing a feature only requires one edit.
# -------------------------------------------------------
NUMERIC_COLS = [
    "elo_home",        # absolute home team strength (pre-match ELO)
    "elo_away",        # absolute away team strength (pre-match ELO)
    "elo_diff",        # positive = home team favored
    "stage_weight",    # match importance multiplier
    "home_restday",    # days since home team last played
    "away_restday",    # days since away team last played
    "rest_day_diff",   # home freshness advantage
    "home_avg_goal",   # home team goals per game in all PRIOR matches (computed in the ELO loop)
    "away_avg_goal",   # away team goals per game in all PRIOR matches (computed in the ELO loop)
    "avg_goal_diff",   # scoring rate gap
    "pressure_rating", # match pressure context
    "year",            # era effect — kept intentionally (not redundant with Date):
                       # captures how tactics/scoring rates evolved 1930→2022
                       # and allows future tournament simulation (pass year=2026)
]
CATEGORICAL_COLS = ["stage",]  # one-hot encoded round name (Group stage, Final, etc.)

# -------------------------------------------------------
# Score parsing
# -------------------------------------------------------
def parse_score(score_str):
    """
    Extract regular-time home and away goals from a score string.
    Handles '2-1', '2–1', '(4) 3–3 (2)' (penalty shootout format).
    Returns (None, None) on failure instead of raising.
    """
    cleaned = re.sub(r"\(\d+\)", "", str(score_str)).strip()
    parts   = re.split(r"[–\-]", cleaned)
    if len(parts) != 2:
        return None, None
    try:
        return int(parts[0].strip()), int(parts[1].strip())
    except ValueError:
        return None, None

def decide_result(home_goals, away_goals):
    """Return 'win', 'lose', or 'draw' from the home team's perspective."""
    if home_goals > away_goals:
        return "win"
    elif home_goals < away_goals:
        return "lose"
    return "draw"

# -------------------------------------------------------
# ELO update components
# -------------------------------------------------------
def surprise_factor(elo_home, elo_away, result):
    """Expected - observed score from home team's perspective."""
    observed = {"win": 1.0, "lose": 0.0, "draw": 0.5}[result]
    expected = 1.0 / (1.0 + 10.0 ** (-(elo_home - elo_away) / 400.0))
    return observed - expected

def decisiveness_factor(home_goals, away_goals, alpha=0.1, gd_cap=7):
    """Scale update by margin of victory."""
    gd = abs(home_goals - away_goals)
    return 1.0 + alpha * math.sqrt(min(gd, gd_cap))

def stage_weight(stage, weights=None, scale=1.0):
    """
    Return the importance multiplier for a given stage.
    scale stretches deviations from 1.0 (used in tuner).
    """
    w = weights if weights is not None else STAGE_WEIGHTS
    base = w.get(stage, 1.0)
    return 1.0 + (base - 1.0) * scale

def apply_decay(team_id, current_year, team_rating, team_last_year,
                base=1500, lam=0.98):
    """Decay a team's rating toward base proportional to years of inactivity."""
    last = team_last_year.get(team_id)
    if last is not None:
        years = current_year - last
        team_rating[team_id] = (
            base + (team_rating[team_id] - base) * (lam ** years)
        )

# -------------------------------------------------------
# Preprocessing for Poisson model
# -------------------------------------------------------
def preprocess(X_train_raw, X_test_raw, numeric_cols, categorical_cols):
    """
    Fit-on-train, transform-both preprocessing pipeline.
    Steps:
        1. Median impute numerics
        2. Standard scale numerics
        3. Most-frequent impute categoricals
        4. One-hot encode categoricals (unknown categories → all zeros)
    Returns (X_train_np, X_test_np) as plain numpy float arrays.
    """
    # --- Numeric ---
    num_imputer = SimpleImputer(strategy="median")
    scaler      = StandardScaler()

    X_train_num = scaler.fit_transform(
        num_imputer.fit_transform(X_train_raw[numeric_cols])
    )
    X_test_num  = scaler.transform(
        num_imputer.transform(X_test_raw[numeric_cols])
    )

    # --- Categorical ---
    cat_imputer = SimpleImputer(strategy="most_frequent")
    encoder     = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    X_train_cat = encoder.fit_transform(
        cat_imputer.fit_transform(X_train_raw[categorical_cols])
    )
    X_test_cat  = encoder.transform(
        cat_imputer.transform(X_test_raw[categorical_cols])
    )

    return (
        np.hstack([X_train_num, X_train_cat]),
        np.hstack([X_test_num,  X_test_cat]),
    )

# -------------------------------------------------------
# Win / Draw / Loss probabilities from independent Poissons
# -------------------------------------------------------
def probs_wdl(mu_home, mu_away, max_goals=15):
    """
    Compute W/D/L probabilities using independent Poisson distributions.

    For each pair of goal totals (i, j) up to max_goals, the joint
    probability is P(home=i) * P(away=j).  Results are summed into
    home-win, draw, and away-win buckets.

    Parameters
    ----------
    mu_home, mu_away : array-like
        Predicted expected goals for home and away teams.
    max_goals : int
        Upper bound for the goal grid (10 captures >99.9% of probability
        mass for typical football lambda values of 0–4).

    Returns
    -------
    p_home_win, p_draw, p_away_win : numpy arrays
    """ 
    mu_home = np.asarray(mu_home, dtype=float) # ensure numpy arrays for vectorized operations
    mu_away = np.asarray(mu_away, dtype=float) # same shape as mu_home

    p_home_win = np.zeros(len(mu_home)) # initialize result arrays
    p_draw     = np.zeros(len(mu_home)) # same length as mu_home
    p_away_win = np.zeros(len(mu_home)) # same length as mu_home

    goals = np.arange(0, max_goals + 1) # possible goal totals from 0 to max_goals

    for i in goals:
        p_i = poisson.pmf(i, mu_home) # shape (n,) probability of home team scoring i goals
        for j in goals:
            p_ij = p_i * poisson.pmf(j, mu_away)   # joint prob shape (n,)
            if i > j:
                p_home_win += p_ij
            elif i == j:
                p_draw     += p_ij
            else:
                p_away_win += p_ij

    return p_home_win, p_draw, p_away_win


def prior_scoring_rate(team_id, team_goals, team_games):
    """Goals per game for a team over matches played BEFORE the current one.
    Returns NaN for a team's first match (imputed downstream by preprocess()).

    The raw dataset's home_avg_goal / away_avg_goal columns are career-long
    constants that include future matches, so they must not be used as features.
    """
    games = team_games[team_id]
    return team_goals[team_id] / games if games else float("nan")
