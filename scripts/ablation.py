# ablation.py
# Which features actually help? Compares the Poisson model under different
# feature sets, on the same time-based split used by poisson_model.py.
#
# Includes the original (leaky) career-average scoring feature so its effect
# is visible. Run after elo_rating.py.
# ============================================================

import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_poisson_deviance, mean_absolute_error

from utils import (
    FEATURES_CSV, MATCH_FILE, NUMERIC_COLS, CATEGORICAL_COLS,
    preprocess,
)

warnings.filterwarnings("ignore")
TRAIN_FRAC, ALPHA = 0.75, 1.0

feat = pd.read_csv(FEATURES_CSV, parse_dates=["date"]).sort_values("date").reset_index(drop=True)

# The raw dataset's avg-goal columns are career-long constants per team
# (they include future matches). Merge them back in as the "leaky" variant.
raw = pd.read_excel(MATCH_FILE, sheet_name="matches_1930_2022")
raw["Date"] = pd.to_datetime(raw["Date"])
career = raw[["Date", "home_team_id", "away_team_id", "home_avg_goal", "away_avg_goal"]].rename(
    columns={"Date": "date", "home_avg_goal": "home_avg_career", "away_avg_goal": "away_avg_career"}
)
# join on keys, not row position (same-day matches can sort differently)
leaky = feat.merge(career, on=["date", "home_team_id", "away_team_id"], how="left", validate="one_to_one")
assert leaky["home_avg_career"].notna().all(), "unmatched rows"
leaky["home_avg_goal"] = leaky["home_avg_career"]
leaky["away_avg_goal"] = leaky["away_avg_career"]
leaky["avg_goal_diff"] = leaky["home_avg_goal"] - leaky["away_avg_goal"]


def evaluate(df, numeric_cols):
    n = int(len(df) * TRAIN_FRAC)
    tr, te = df.iloc[:n], df.iloc[n:]
    Xtr, Xte = preprocess(tr[numeric_cols + CATEGORICAL_COLS],
                          te[numeric_cols + CATEGORICAL_COLS],
                          numeric_cols, CATEGORICAL_COLS)
    scores = {}
    for side, col in (("home", "home_goals"), ("away", "away_goals")):
        y_tr, y_te = tr[col].astype(int), te[col].astype(int)
        model = PoissonRegressor(alpha=ALPHA, max_iter=3000).fit(Xtr, y_tr)
        mu = np.clip(model.predict(Xte), 1e-12, None)
        scores[side] = mean_poisson_deviance(y_te, mu)
    return scores


def baseline(df):
    n = int(len(df) * TRAIN_FRAC)
    tr, te = df.iloc[:n], df.iloc[n:]
    return {
        side: mean_poisson_deviance(te[col].astype(int),
                                    np.full(len(te), tr[col].mean()))
        for side, col in (("home", "home_goals"), ("away", "away_goals"))
    }


no_avg = [c for c in NUMERIC_COLS if "avg_goal" not in c]
no_elo = [c for c in no_avg if not c.startswith("elo") and c != "elo_diff"]

rows = [
    ("Constant mean (no model)",            baseline(feat)),
    ("No ELO, no scoring-rate features",    evaluate(feat, no_elo)),
    ("ELO, no scoring-rate features",       evaluate(feat, no_avg)),
    ("ELO + prior-only scoring rate (used)", evaluate(feat, NUMERIC_COLS)),
    ("ELO + career avg (leaky, not used)",  evaluate(leaky, NUMERIC_COLS)),
]

print(f"Test set = newest {int((1 - TRAIN_FRAC) * 100)}% of matches. Lower deviance is better.\n")
print(f"{'Feature set':40s} {'home dev':>9s} {'away dev':>9s}")
for name, s in rows:
    print(f"{name:40s} {s['home']:9.3f} {s['away']:9.3f}")
