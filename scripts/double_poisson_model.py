# double_poisson_model.py
# Double Poisson regression — adds a dispersion parameter phi
# on top of standard Poisson. Use this to check whether
# goal counts are over- or under-dispersed vs plain Poisson.
#
# phi ~ 1.0  → data is essentially Poisson, stick with poisson_model.py
# phi < 0.95 → underdispersed (goals cluster tightly around mean)
# phi > 1.05 → overdispersed (more variance than Poisson expects)
#
# Run order: elo_tuner.py → elo_rating.py → THIS FILE
# (can run alongside poisson_model.py, they are independent)
# ============================================================

import os
import numpy as np
import pandas as pd
import warnings
from scipy.optimize import minimize
from scipy.special import gammaln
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
TRAIN_FRAC = 0.75
L2         = 1e-4   # L2 penalty on weights (keeps them from blowing up)
MAX_ITER   = 300    # optimizer iterations (increase if not converging)
TOL        = 1e-6   # optimizer convergence tolerance

# Output file — separate from standard Poisson output
DP_PREDICTIONS_XLSX = PREDICTIONS_XLSX.with_name("double_poisson_predictions.xlsx")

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
# STEP 2 — Train / test split (same logic as poisson_model.py)
# ============================================================
n_train = int(len(feat_df) * TRAIN_FRAC)

X_train_raw = feat_df[NUMERIC_COLS + CATEGORICAL_COLS].iloc[:n_train]
X_test_raw  = feat_df[NUMERIC_COLS + CATEGORICAL_COLS].iloc[n_train:]

yh_train = feat_df["home_goals"].astype(int).iloc[:n_train].values
ya_train = feat_df["away_goals"].astype(int).iloc[:n_train].values
yh_test  = feat_df["home_goals"].astype(int).iloc[n_train:].values
ya_test  = feat_df["away_goals"].astype(int).iloc[n_train:].values

# ============================================================
# STEP 3 — Preprocessing (same as poisson_model.py)
# ============================================================
X_train, X_test = preprocess(
    X_train_raw, X_test_raw, NUMERIC_COLS, CATEGORICAL_COLS
)

X_all_raw    = feat_df[NUMERIC_COLS + CATEGORICAL_COLS]
X_all, _     = preprocess(X_all_raw, X_all_raw, NUMERIC_COLS, CATEGORICAL_COLS)

print(f"Train: {X_train.shape[0]} matches | Test: {X_test.shape[0]} matches")
print(f"Features after preprocessing: {X_train.shape[1]} columns")

# ============================================================
# STEP 4 — Double Poisson negative log-likelihood
#
# Standard Poisson assumes variance = mean.
# Double Poisson adds phi to relax this:
#   log p(y | mu, phi) ≈ 0.5*log(phi) - phi*mu
#                        + phi*y*log(mu) - phi*log(y!)
#                        - log Z(mu, phi)
#
# Z(mu, phi) is a normalizing constant with no closed form.
# We approximate it by summing over y = 0..y_max (truncation).
#
# Parameters being optimized:
#   w         : coefficient vector (one per feature)
#   b         : intercept
#   log_phi   : log of dispersion parameter (unconstrained → phi always > 0)
# ============================================================

def double_poisson_nll(params, X, y, y_max, l2):
    """
    Negative log-likelihood for Double Poisson regression.
    params = [w_0 ... w_p-1, b, log_phi]
    """
    p       = X.shape[1]
    w       = params[:p]
    b       = params[p]
    log_phi = params[p + 1]
    phi     = np.exp(log_phi)

    # predicted mean via log link: mu = exp(Xw + b)
    mu = np.exp(X @ w + b)

    # log of unnormalized probability mass for observed y
    log_unnorm = (
        0.5 * np.log(phi)
        - phi * mu
        + phi * y * np.log(mu)
        - phi * gammaln(y + 1)
    )

    # approximate log Z(mu, phi) via truncated sum over k = 0..y_max
    k         = np.arange(y_max + 1, dtype=float)          # shape (K,)
    log_terms = (
        0.5 * np.log(phi)                                   # scalar
        - (phi * mu)[:, None]                               # (n, 1)
        + phi * k[None, :] * np.log(mu)[:, None]            # (n, K)
        - phi * gammaln(k + 1)[None, :]                      # (n, K)
    )

    # numerically stable logsumexp across k dimension
    m    = np.max(log_terms, axis=1)
    logZ = m + np.log(np.sum(np.exp(log_terms - m[:, None]), axis=1))

    nll = -np.sum(log_unnorm - logZ)

    # L2 regularization on weights only (not intercept, not log_phi)
    nll += l2 * float(np.dot(w, w))

    return float(nll)


# ============================================================
# STEP 5 — Fit function
# Uses L-BFGS-B optimizer (good for medium-sized dense problems)
# ============================================================

def fit_double_poisson(X, y, l2=L2, max_iter=MAX_ITER, tol=TOL):
    """
    Fit Double Poisson regression on (X, y).
    Returns dict with: coef, intercept, phi, y_max
    """
    n, p  = X.shape
    y_max = int(np.max(y) * 1.2 + 10)   # truncation with 20% cushion

    # Initial parameter guess:
    #   weights = 0, intercept = log(mean(y)), log_phi = 0 (phi=1 = Poisson)
    x0 = np.concatenate([
        np.zeros(p),
        [np.log(y.mean() + 1e-6), 0.0]
    ])

    result = minimize(
        fun=double_poisson_nll,
        x0=x0,
        args=(X, y.astype(float), y_max, float(l2)),
        method="L-BFGS-B",
        options={"maxiter": max_iter, "ftol": tol},
    )

    if not result.success:
        print(f"  Warning: optimizer did not fully converge: {result.message}")

    return {
        "coef":      result.x[:p].copy(),
        "intercept": float(result.x[p]),
        "phi":       float(np.exp(result.x[p + 1])),
        "y_max":     y_max,
    }


def predict_double_poisson(model_params, X):
    """Predict mean goals (mu) from fitted Double Poisson params."""
    return np.exp(X @ model_params["coef"] + model_params["intercept"])


# ============================================================
# STEP 6 — Train on training set
# ============================================================
print("\n--- Fitting Double Poisson (home goals) ---")
params_home = fit_double_poisson(X_train, yh_train)
print(f"  phi (home) = {params_home['phi']:.4f}  "
      f"({'underdispersed' if params_home['phi'] < 0.95 else 'overdispersed' if params_home['phi'] > 1.05 else 'essentially Poisson'})")

print("--- Fitting Double Poisson (away goals) ---")
params_away = fit_double_poisson(X_train, ya_train)
print(f"  phi (away) = {params_away['phi']:.4f}  "
      f"({'underdispersed' if params_away['phi'] < 0.95 else 'overdispersed' if params_away['phi'] > 1.05 else 'essentially Poisson'})")

# ============================================================
# STEP 7 — Predict on test set and full dataset
# ============================================================
mu_home_test = np.clip(predict_double_poisson(params_home, X_test), 1e-12, None)
mu_away_test = np.clip(predict_double_poisson(params_away, X_test), 1e-12, None)

mu_home_all  = np.clip(predict_double_poisson(params_home, X_all),  1e-12, None)
mu_away_all  = np.clip(predict_double_poisson(params_away, X_all),  1e-12, None)

# ============================================================
# STEP 8 — Evaluation on held-out test set
# ============================================================
print("\n=== TEST SET EVALUATION (newest 25% of matches) ===")
print(f"  [Home goals]  MAE: {mean_absolute_error(yh_test, mu_home_test):.4f} "
      f"| Poisson deviance: {mean_poisson_deviance(yh_test, mu_home_test):.4f}")
print(f"  [Away goals]  MAE: {mean_absolute_error(ya_test, mu_away_test):.4f} "
      f"| Poisson deviance: {mean_poisson_deviance(ya_test, mu_away_test):.4f}")

print(f"\n  Dispersion summary:")
print(f"    phi (home) = {params_home['phi']:.4f}  |  phi (away) = {params_away['phi']:.4f}")
print(f"    If both phi values are close to 1.0, standard Poisson is sufficient.")

# ============================================================
# STEP 9 — W/D/L probabilities
# ============================================================
pH, pD, pA = probs_wdl(mu_home_all, mu_away_all)

# ============================================================
# STEP 10 — Attach predictions to DataFrame and save
# ============================================================
feat_df["mu_home_dp"]    = mu_home_all
feat_df["mu_away_dp"]    = mu_away_all
feat_df["p_home_win_dp"] = pH
feat_df["p_draw_dp"]     = pD
feat_df["p_away_win_dp"] = pA

SHOW_COLS = [
    "date", "home_team", "away_team", "stage",
    "elo_home", "elo_away",
    "home_restday", "away_restday",
    "home_avg_goal", "away_avg_goal",
    "home_goals", "away_goals",
    "mu_home_dp", "mu_away_dp",
    "p_home_win_dp", "p_draw_dp", "p_away_win_dp",
]

pd.set_option("display.float_format", "{:.3f}".format)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 300)
print("\n--- Last 10 matches ---")
print(feat_df[SHOW_COLS].tail(10).to_string(index=False))

os.makedirs(os.path.dirname(DP_PREDICTIONS_XLSX), exist_ok=True)
feat_df[SHOW_COLS].to_excel(DP_PREDICTIONS_XLSX, index=False, engine="openpyxl")
print(f"\nSaved to: {DP_PREDICTIONS_XLSX}")
