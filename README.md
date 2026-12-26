# Premier League Match Prediction Model

![tests](https://github.com/oscarjackson123/Premier-League-Machine-Learning-Predictions/actions/workflows/tests.yml/badge.svg)

This project predicts how the rest of the 2026/27 Premier League season will go. It estimates how strong each team is right now, turns that into expected goals for every remaining match, and plays out the rest of the season 10,000 times.

I started it in the summer of 2026 while studying AI at the University of Bergen. The first version had some issues, so I went through it again in December and fixed them. I chose the direction and the ideas to test, and used Claude to write much of the code.

## How it works

1. Each team has an ELO rating that goes up or down after every match. Over the summer a team keeps 65% of its distance from the average, and promoted teams start at the average rating of the teams that went down.
2. The model also looks at shots on target for and against over the last 20 matches.
3. Two Poisson regressions turn the difference in ELO and shots into expected goals, one for the home team and one for the away team.
4. The simulation starts from the current table and plays the remaining matches 10,000 times, updating ELO along the way.

## Results

Each season from 2016/17 to 2025/26 is predicted using only the seasons before it, 3,800 matches in total. Log loss measures how good the probabilities are, and lower is better.

| Model | Accuracy | Log loss |
|---|---|---|
| Always the same probabilities (how often home, draw and away happen) | 44.6% | 1.067 |
| First version, tested without future data | 47.3% | 1.261 |
| Current model | 54.2% | 0.967 |
| Bookmaker (Bet365) | 55.6% | 0.953 |

To check the simulation, I predicted the final table in the same ten seasons with 160 matches played. The model missed by 5.5 points per team on average, against 6.9 if every team just keeps its current points per match. The 80% intervals held the real result 77% of the time, so they are a bit too narrow.

I follow a lot of football, so I had opinions about what should matter, and tested them one at a time. Shots on target helped the most. Form over the last 5 matches barely helped, and head-to-head record and rest days didn't help at all.

## What I fixed from the first version

- Team strength was calculated with matches from the test period, so the 37.1% accuracy I reported couldn't be trusted. The numbers for a match now only use matches played before it, and there is a test for that.
- The test set was only 194 matches. It is now ten full seasons.
- XGBoost overfitted and was too confident. When it gave the home team more than an 80% chance, the home team won 64% of the time. I replaced it with the goal model above.

The old code and the full list are in [first_version](first_version).

## Limitations

The model doesn't know about injuries, transfers, new managers or European matches. Expected goals (xG) is only in the data for the current season, so I couldn't train on it.

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python download_data.py
python -m src.simuler
python -m src.figur
```

`python -m src.maalmodell` prints the results table, `python -m src.ideer` tests the football ideas and `python -m pytest` runs the tests.

## Files

| File | Description |
|---|---|
| `src/data.py` | Loads and checks the match data |
| `src/features.py` | ELO, form and shots |
| `src/evaluate.py` | Metrics, baselines and testing season by season |
| `src/ideer.py` | Tests the football ideas |
| `src/maalmodell.py` | The goal model |
| `src/simuler.py` | Simulates the rest of the season |
| `src/sjekk_simulering.py` | Checks the simulation on ten old seasons |
| `src/figur.py` | Makes the table image |

Match data is from [football-data.co.uk](https://www.football-data.co.uk).
