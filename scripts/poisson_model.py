# poisson_model.py
# Standard Poisson regression for predicting home and away goals.
# Reads elo_features.csv from elo_rating.py.
#
# Run order: elo_tuner.py → elo_rating.py → THIS FILE
# ============================================================

import os
import numpy as np
import pandas as pd
import warnings
from sklearn.linear_model import PoissonRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_poisson_deviance

from utils import (
    FEATURES_CSV, PREDICTIONS_XLSX,
    NUMERIC_COLS, CATEGORICAL_COLS,
    preprocess, probs_wdl,
)

warnings.filterwarnings("ignore")

# ============================================================
# Settings — edit here
# ============================================================
TRAIN_FRAC  = 0.75
ALPHA_GRID  = [0.0, 1e-3, 1e-2, 0.1, 1.0]
MAX_ITER    = 2000
N_CV_SPLITS = 5

# ============================================================
# STEP 1 — Load data
# ============================================================
if not os.path.exists(FEATURES_CSV):
    raise FileNotFoundError(
        f"Features file not found: {FEATURES_CSV}\n"
        "Please run elo_rating.py first."
    )

feat_df = pd.read_csv(FEATURES_CSV, parse_dates=["date"])
feat_df = feat_df.sort_values("date").reset_index(drop=True)
print(f"Loaded {len(feat_df)} matches.")

# ============================================================
# STEP 2 — Train / test split
# Time-based: oldest TRAIN_FRAC of matches = train,
# newest (1 - TRAIN_FRAC) = test. Never shuffle.
# ============================================================
n_train = int(len(feat_df) * TRAIN_FRAC)

X_train_raw = feat_df[NUMERIC_COLS + CATEGORICAL_COLS].iloc[:n_train]
X_test_raw  = feat_df[NUMERIC_COLS + CATEGORICAL_COLS].iloc[n_train:]

yh_train = feat_df["home_goals"].astype(int).iloc[:n_train]
ya_train = feat_df["away_goals"].astype(int).iloc[:n_train]
yh_test  = feat_df["home_goals"].astype(int).iloc[n_train:]
ya_test  = feat_df["away_goals"].astype(int).iloc[n_train:]

# ============================================================
# STEP 3 — Preprocessing (explicit steps, no pipeline wrapper)
# Fit on train only, apply same transform to test.
# preprocess() lives in utils.py and does:
#   1. Median impute numerics
#   2. Standard scale numerics
#   3. Most-frequent impute categoricals
#   4. One-hot encode categoricals
#   5. Returns plain numpy arrays ready for the model
# ============================================================
X_train, X_test = preprocess(
    X_train_raw, X_test_raw, NUMERIC_COLS, CATEGORICAL_COLS
)

# Refit on full dataset for final predictions
X_all_raw       = feat_df[NUMERIC_COLS + CATEGORICAL_COLS]
X_all, _        = preprocess(X_all_raw, X_all_raw, NUMERIC_COLS, CATEGORICAL_COLS)

print(f"Train: {X_train.shape[0]} matches | Test: {X_test.shape[0]} matches")
print(f"Features after preprocessing: {X_train.shape[1]} columns")

# ============================================================
# STEP 4 — Manual grid search over alpha (regularization)
# Uses TimeSeriesSplit so validation folds are always
# chronologically AFTER training folds — no future leakage.
# ============================================================
cv = TimeSeriesSplit(n_splits=N_CV_SPLITS)

print("\n--- Grid search: home goals ---")
best_alpha_home, best_score_home = None, np.inf # lower deviance = better fit
for alpha in ALPHA_GRID:
    model = PoissonRegressor(alpha=alpha, max_iter=MAX_ITER)
    fold_scores = []
    for tr_idx, va_idx in cv.split(X_train):
        model.fit(X_train[tr_idx], yh_train.iloc[tr_idx])
        yhat = np.clip(model.predict(X_train[va_idx]), 1e-12, None) # avoid zeroes for deviance
        fold_scores.append(mean_poisson_deviance(yh_train.iloc[va_idx], yhat)) # lower deviance = better fit
    mean_score = np.mean(fold_scores) # average deviance across folds
    print(f"  alpha={alpha:.4f}  cv_deviance={mean_score:.5f}")
    if mean_score < best_score_home:
        best_score_home = mean_score
        best_alpha_home = alpha

print(f"  → Best alpha (home): {best_alpha_home}")

print("\n--- Grid search: away goals ---")
best_alpha_away, best_score_away = None, np.inf
for alpha in ALPHA_GRID:
    model = PoissonRegressor(alpha=alpha, max_iter=MAX_ITER)
    fold_scores = []
    for tr_idx, va_idx in cv.split(X_train):
        model.fit(X_train[tr_idx], ya_train.iloc[tr_idx])
        yhat = np.clip(model.predict(X_train[va_idx]), 1e-12, None)
        fold_scores.append(mean_poisson_deviance(ya_train.iloc[va_idx], yhat))
    mean_score = np.mean(fold_scores)
    print(f"  alpha={alpha:.4f}  cv_deviance={mean_score:.5f}")
    if mean_score < best_score_away:
        best_score_away = mean_score
        best_alpha_away = alpha

print(f"  → Best alpha (away): {best_alpha_away}")

# ============================================================
# STEP 5 — Final training with best alpha on full train set
# ============================================================
model_home = PoissonRegressor(alpha=best_alpha_home, max_iter=MAX_ITER)
model_home.fit(X_train, yh_train)

model_away = PoissonRegressor(alpha=best_alpha_away, max_iter=MAX_ITER)
model_away.fit(X_train, ya_train)

# ============================================================
# STEP 6 — Predict on test set (evaluation) and full dataset
# ============================================================
# Clip predictions to avoid zeroes, which cause issues for deviance and WDL probs.
mu_home_test = np.clip(model_home.predict(X_test), 1e-12, None)
mu_away_test = np.clip(model_away.predict(X_test), 1e-12, None)

# For final predictions on the full dataset (for WDL probs and output file)
mu_home_all  = np.clip(model_home.predict(X_all),  1e-12, None)
mu_away_all  = np.clip(model_away.predict(X_all),  1e-12, None)

# ============================================================
# STEP 7 — Evaluation on held-out test set only
# ============================================================
print("\n=== TEST SET EVALUATION (newest 25% of matches) ===")
print(f"  [Home goals]  MAE: {mean_absolute_error(yh_test, mu_home_test):.4f} "
      f"| Poisson deviance: {mean_poisson_deviance(yh_test, mu_home_test):.4f}")
print(f"  [Away goals]  MAE: {mean_absolute_error(ya_test, mu_away_test):.4f} "
      f"| Poisson deviance: {mean_poisson_deviance(ya_test, mu_away_test):.4f}")

# ============================================================
# STEP 8 — W/D/L probabilities from independent Poissons
# ============================================================
pH, pD, pA = probs_wdl(mu_home_all, mu_away_all)

# ============================================================
# STEP 9 — Attach predictions to DataFrame and save
# ============================================================
feat_df["mu_home_poisson"]    = mu_home_all
feat_df["mu_away_poisson"]    = mu_away_all
feat_df["p_home_win_poisson"] = pH
feat_df["p_draw_poisson"]     = pD
feat_df["p_away_win_poisson"] = pA

SHOW_COLS = [
    "date", "year", "home_team", "away_team", "stage",
    "elo_home", "elo_away",
    "home_restday", "away_restday",
    "home_avg_goal", "away_avg_goal",
    "home_goals", "away_goals",
    "mu_home_poisson", "mu_away_poisson",
    "p_home_win_poisson", "p_draw_poisson", "p_away_win_poisson",
]

pd.set_option("display.float_format", "{:.3f}".format)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 300)
print("\n--- Last 10 matches ---")
print(feat_df[SHOW_COLS].tail(10).to_string(index=False))

os.makedirs(os.path.dirname(PREDICTIONS_XLSX), exist_ok=True)
feat_df[SHOW_COLS].to_excel(PREDICTIONS_XLSX, index=False, engine="openpyxl")
print(f"\nSaved to: {PREDICTIONS_XLSX}")
