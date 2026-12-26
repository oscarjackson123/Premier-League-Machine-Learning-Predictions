# Premier League Match Prediction Model

![tests](https://github.com/oscarjackson123/Premier-League-Machine-Learning-Predictions/actions/workflows/tests.yml/badge.svg)

A machine learning model that predicts Premier League match outcomes for the 2026/27 season. Built as a self-directed summer project while studying AI at the University of Bergen (UIB).

## What it does

- Predicts the result (home win / draw / away win) for all 380 matches in the 2026/27 Premier League season
- Outputs win probabilities for each match (P(H), P(D), P(A))
- Simulates the full season 1000 times using Monte Carlo simulation to estimate each team's chances of winning the title, finishing top 4, or getting relegated

## How it works

The model uses XGBoost, which builds decision trees sequentially where each tree learns from the mistakes of the previous one. I originally chose it over logistic regression and random forest based on accuracy on a small test set. The evaluation below shows that this was the wrong choice, and the model is being rebuilt (see `ROADMAP.md`).

### Features

| Feature | Description |
|---|---|
| ELO rating | A rating system where teams gain or lose points based on match results. Initialized using total historical points so that clubs like Arsenal and Man Utd start higher than newly promoted sides |
| Recent form | Average points per game over the last 5 matches |
| Goals scored/conceded | Average over the last 5 matches |
| FDR (Fixture Difficulty Rating) | Official Premier League difficulty rating per fixture (1=easy, 5=hard) |
| H2H (Head-to-Head) | Historical win/draw/loss ratio between the two teams |

### Training

- Data: 23 seasons of Premier League data (2003/04 to 2025/26), sourced from [football-data.co.uk](https://www.football-data.co.uk)
- `model.py` was tested on 194 matches from January to May 2026 and got 37.1% accuracy. That test set is too small, and some features leaked information from the test period, so I no longer use that number

### Evaluation

Models are now tested with walk-forward validation: each season from 2016/17 to 2025/26 is predicted using only the seasons before it, 3,800 matches in total. Lower is better for log loss, Brier and RPS.

| Model | Accuracy | Log loss | Brier | RPS |
|---|---|---|---|---|
| Class frequencies (always home) | 44.6% | 1.067 | 0.645 | 0.233 |
| Bookmaker (Bet365) | 55.6% | 0.953 | 0.564 | 0.194 |
| Current XGBoost, leakage removed | 47.3% | 1.261 | 0.702 | 0.244 |

The current XGBoost model picks the right result more often than always guessing home, but its probabilities are worse than just using the historical frequencies, because it is far too confident. This also means the published 2026/27 predictions and simulated table should not be trusted yet.

The two baselines come from `src/evaluate.py`, the XGBoost row from `audit/audit.py`.

### Monte Carlo simulation

Rather than always picking the most likely result, the model runs the full season 1000 times. In each run, match results are sampled randomly based on the model's probabilities. This gives a more realistic picture of how the season could play out, for example "Arsenal wins the title in 44% of simulations", rather than a single fixed prediction.

## Limitations

The model is based on historical match data only and does not account for:
- Manager changes between seasons
- Transfer activity and squad changes
- Injuries or suspensions

This means teams going through big changes may be over or underestimated. Adding pre-season odds or transfer data as features would likely improve this.

## Files

| File | Description |
|---|---|
| `src/data.py` | Loads and validates all seasons |
| `src/evaluate.py` | Metrics, baselines and walk-forward validation |
| `tests/` | Tests, run on every push |
| `audit/audit.py` | Audit of the original model |
| `model.py` | Original model, predictions and simulation (still has absolute paths) |
| `download_data.py` | Downloads the historical match data |
| `data/2027.csv` | Fixture list for 2026/27 |
| `data/fdr_2027.csv` | Fixture difficulty ratings for 2026/27 |
| `data/fixture_predictions_2027.csv` | Predictions from the original model |
| `data/simulated_table_2027.csv` | Simulated table from the original model |

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python download_data.py
python -m src.evaluate
python -m pytest
```

## Tools and libraries

- Python
- pandas, numpy
- XGBoost
- scikit-learn

## About

Built during summer 2026 as a self-directed learning project alongside the Kaggle ML micro-courses and Anthropic's courses on building with AI. Claude was used as a learning aid throughout the process.
