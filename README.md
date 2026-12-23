# FIFA World Cup 2026 Match Predictor

A machine-learning pipeline that predicts the outcome and scoreline of every **group-stage match at the 2026 FIFA World Cup**, trained on every World Cup match from 1930 to 2022 (~950 matches across 22 tournaments).

The emphasis of this project is **methodological rigor**: leakage-safe feature engineering, walk-forward validation by tournament, and an ensemble that blends a Poisson goal model with a direct outcome classifier.

## Sample predictions

| Date | Fixture | Predicted score | P(home) | P(draw) | P(away) |
|------|---------|:---:|:---:|:---:|:---:|
| Jun 11 | Mexico vs South Africa | 2–1 | 0.55 | 0.22 | 0.22 |
| Jun 13 | Brazil vs Morocco | 1–0 | 0.62 | 0.23 | 0.15 |
| Jun 14 | Netherlands vs Japan | 1–0 | 0.58 | 0.23 | 0.18 |
| Jun 16 | Argentina vs Algeria | 2–0 | 0.70 | 0.18 | 0.12 |
| Jun 16 | France vs Senegal | 2–0 | 0.63 | 0.22 | 0.16 |
| Jun 17 | England vs Croatia | 1–0 | 0.45 | 0.28 | 0.27 |

Full predictions for all 72 group-stage fixtures are in [`output/predictions_2026.csv`](output/predictions_2026.csv).

## How it works

### 1. Leakage-safe feature engineering
Features for every match are built **only from information available before that tournament edition began**. A single chronological pass over 1930–2022 freezes all feature rows for an edition *before* any of that edition's results update team state. Features include:

- **Internal Elo ratings** maintained match-by-match with host-nation venue adjustments
- **External Elo snapshots** (rating, rank, momentum, win rate) joined as-of each match date — never from the future
- **FIFA rankings** (applied only from 2000 onward, when they become meaningful)
- **Career and head-to-head records** — points per game, goals for/against, H2H win/draw rates
- **Rolling xG estimates** (exponentially blended where expected-goals data exists)
- **Manager features** — World Cup experience, win rate, editions coached, knockout matches
- **Tournament context** — host status, field size, prior titles won

### 2. Model ensemble
- Two `GradientBoostingRegressor` models predict expected goals for each side; an independent-**Poisson** model converts goal rates into win/draw/loss probabilities and most-likely scorelines.
- A `GradientBoostingClassifier` predicts win/draw/loss **directly**, with balanced class weights so draws aren't drowned out.
- The two probability estimates are **blended**, with the blend weight selected on out-of-fold validation data (accuracy, ties broken by log loss).
- Predicted scorelines are constrained to be **consistent with the predicted outcome** (a predicted draw always gets a drawn scoreline).
- Training uses **exponential recency weighting**, so modern football counts more than 1930s results.

### 3. Honest validation
- **Walk-forward cross-validation by tournament**: for each World Cup from 1998 on, the model is trained only on strictly earlier editions and evaluated on that edition — exactly how it would have been used in real time.
- **2022 is held out** from blend selection and reported separately (overall and group-stage-only accuracy / log loss), including comparison against a majority-class baseline.

Results from the current pipeline run:

| Metric | Value |
|--------|:---:|
| Walk-forward accuracy (1998–2022, out-of-fold) | **54.5%** |
| Majority-class baseline over the same matches | 43.1% |
| 2022 World Cup holdout accuracy | **60.9%** |
| 2022 group-stage-only holdout accuracy | **60.4%** |
| Walk-forward log loss | 1.00 |

Predicting win/draw/loss in international football is genuinely hard (bookmakers land around 55–60% on top leagues), so beating the naive baseline by 11+ points out-of-sample — with zero look-ahead leakage — is the headline result. Running the pipeline prints all metrics before writing predictions.

## How it did: the real 2026 group stage

The model was trained only on 1930-2022 data, so the 2026 group stage
is a true out-of-sample test. Scored against the actual results of all
72 group-stage matches:

| Metric | Value |
|--------|:---:|
| Outcome accuracy (72 matches) | **58.3%** |
| Best constant-guess baseline (hindsight) | 47.2% |
| Log loss | 0.93 |
| Exact scoreline rate | 9.7% |

Highest-confidence correct calls: Germany vs Curaçao (predicted Home win, actual 7-1); Argentina vs Algeria (predicted Home win, actual 3-0); Brazil vs Haiti (predicted Home win, actual 3-0).

Worst misses: Uruguay vs Cape Verde (predicted Home win, actual 2-2); Spain vs Cape Verde (predicted Home win, actual 0-0); England vs Ghana (predicted Home win, actual 0-0).

To compare match by match, see the predictions in [`output/predictions_2026.csv`](output/predictions_2026.csv)
and the actual results in [`data/results_2026.csv`](data/results_2026.csv).

## Project structure

```
├── fifa_wc2026_pipeline.py      # Full pipeline: features → training → validation → predictions
├── data/
│   ├── matches_1930_2022.csv    # Every WC match 1930–2022 (scores, xG, managers, rounds)
│   ├── elo_ratings_wc2026.csv   # Historical external Elo snapshots by country
│   ├── fifa_ranking_20221006.csv# FIFA rankings before the 2022 World Cup
│   ├── fifa_ranking_20260608.csv# FIFA rankings before the 2026 World Cup
│   ├── schedule_2026.csv        # 2026 group-stage fixtures (72 matches)
│   ├── results_2026.csv         # Actual 2026 group-stage results (72 matches)
│   ├── wc_coaches_2026.csv      # 2026 squad coaches
│   ├── wc_tournaments.csv       # Tournament metadata (hosts, field size, champions)
│   └── ...                      # Groups, qualifying summaries, all-time team stats
├── output/
│   └── predictions_2026.csv     # Predicted scoreline + outcome probabilities per fixture
└── requirements.txt
```

## Running it

```bash
pip install -r requirements.txt
python fifa_wc2026_pipeline.py
```

Optionally write predictions elsewhere:

```bash
python fifa_wc2026_pipeline.py --output my_predictions.csv
```

## Design decisions worth noting

- **Team-name canonicalization** across 96 years of history (West Germany → Germany, Czechoslovakia → Czechia, Zaire → Congo DR, …), with a separate alias map for the external Elo source.
- **No same-edition leakage**: even matches earlier in the *same* tournament never influence a match's features — features reflect strictly pre-tournament knowledge, matching the real prediction setting where all group fixtures are forecast before the tournament starts.
- **Blend selection on out-of-fold data only**, with the most recent World Cup (2022) held back entirely as a final sanity check.

## License

MIT
