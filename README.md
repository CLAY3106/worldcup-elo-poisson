# World Cup Match Prediction: ELO ratings + Poisson regression

A pipeline that rates every national team with a custom ELO system and then predicts goals scored in World Cup matches with Poisson regression. Trained on 964 matches from 1930 to 2022.

Built for CS486 (Kalamazoo College) as a three-person team project. This repo holds the parts I wrote: the ELO system, its tuner, both Poisson models, and the shared utilities. The full team repo, including my teammates' models, is at [narynbekkyzy/WorldCup_Prediction_2026](https://github.com/narynbekkyzy/WorldCup_Prediction_2026).

## How it works

1. **ELO rating (`elo_rating.py`).** Matches are processed in date order. Each match moves both teams' ratings by `K × surprise × stage weight × margin factor`. Ratings decay toward 1500 between tournaments, so long-inactive teams drift back to average.
2. **Poisson regression (`poisson_model.py`).** Pre-match ELO, ELO gap, rest days, scoring rate, match stage and year predict the expected goals for each side. Expected goals are turned into win, draw and loss probabilities.
3. **Double Poisson (`double_poisson_model.py`).** The same features with an extra dispersion parameter, to test whether goal counts are more or less spread out than Poisson assumes.
4. **Tuning (`elo_tuner.py`).** Grid search over `K`, decay, margin weight and stage-weight scale.

Every feature for a match is computed from information available before that match. The split is by time (oldest 75% train, newest 25% test), never shuffled.

## Results

Test set is the newest 25% of matches (241 matches). Lower Poisson deviance is better. Reproduce with `python scripts/ablation.py`.

| Feature set | Home goals | Away goals |
|---|---|---|
| Constant mean (no model) | 1.539 | 1.272 |
| No ELO, no scoring-rate features | 1.388 | 1.269 |
| ELO, no scoring-rate features | 1.339 | 1.190 |
| **ELO + prior-only scoring rate (used)** | **1.319** | **1.179** |
| ELO + career average (leaky, not used) | 1.213 | 1.093 |

What this says, plainly:

- The model beats a constant-mean baseline, and ELO is responsible for a real share of that gain. The improvement is moderate, not dramatic. Football goals are noisy.
- Double Poisson did not help. Home-goal deviance was 1.433 against 1.319 for standard Poisson, and away goals were about equal (1.183 vs 1.179). Fitted dispersion was 0.86 for home goals and 1.08 for away goals, close enough to 1 that plain Poisson is the better choice.
- Tuning ELO hyperparameters barely matters. The best grid setting (`K=20, decay=0.9, margin=0.2, stage scale=0.5`) scored 1.264 against roughly 1.277 for the defaults in `elo_rating.py`, about a 1% gain. The defaults are kept.
- Final ELO after the 2022 World Cup, with the default settings: France 1664, Netherlands 1635, Germany 1631, Brazil 1620, Argentina 1612.

### A leakage bug I found and fixed

The raw dataset has `home_avg_goal` and `away_avg_goal` columns that are described as a team's scoring rate in that tournament. They are not. Each team has one constant value across all 90+ years (Argentina is 2.0508 in every tournament from 1930 to 2022), so the column contains future matches. An earlier version of this project used it as a feature, which made test scores look better than they are (1.213 and 1.093 in the last row above).

The pipeline now computes goals per game from each team's prior matches only. The leaky variant is kept in `ablation.py` so the difference stays visible.

## Run it

```bash
pip install -r requirements.txt
```

The match data is not included. Put the file at `dataset/matches_1930_2022.xlsx` (sheet `matches_1930_2022`). Columns used: team names and IDs, `Score`, `Round`, `Date`, `home_restday`, `away_restday`, `pressure_rating`.

```bash
cd scripts
python elo_tuner.py            # optional: grid search over 256 combinations
python elo_rating.py           # writes results/elo_features.csv
python poisson_model.py        # writes results/poisson_predictions.xlsx
python double_poisson_model.py # writes results/double_poisson_predictions.xlsx
python ablation.py             # feature-set comparison table
```

`elo_rating.py` must run before the other three. Paths are defined once in `scripts/utils.py` and are relative to the repo root.

## Limits

- Only World Cup matches are used (964 matches over 92 years), so a team's rating changes at most a few times every four years. Qualifiers and friendlies would give far more signal.
- No 2026 forecast is included. Predicting the 2026 tournament needs the 2026 fixtures and group draw, which this repo does not contain.
- Matches that went to penalties are scored by the result before the shootout; shootout goals are ignored.

## Credits

ELO system, tuner, Poisson and Double Poisson models, and utilities by Son Le. The gradient boosting, linear and logistic models (Nailia Narynbek kyzy) and the Monte Carlo script (GitHub: altanshagai715) live in the team repo linked above.
