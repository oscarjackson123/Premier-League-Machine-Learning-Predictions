# Premier League Match Prediction Model

![tests](https://github.com/oscarjackson123/Premier-League-Machine-Learning-Predictions/actions/workflows/tests.yml/badge.svg)

This project predicts how the rest of the 2026/27 Premier League season will go. It estimates how strong each team is, turns that into expected goals for every remaining match, and plays out the rest of the season 10,000 times.

I started it in the summer of 2026 while studying AI at the University of Bergen. The first version had some issues, so I went through it again in December and fixed them.

## How it works

1. Each team has an ELO rating that goes up or down after every match. Over the summer a team keeps 65% of its distance from the average. Promoted teams start at the average rating of the teams that went down.
2. The model also uses shots on target for minus against, averaged over the last 20 matches.
3. Two Poisson regressions turn the difference in ELO and shots into expected goals, one for the home team and one for the away team.
4. The simulation starts from the current table and plays the remaining matches 10,000 times. ELO is updated along the way.

The numbers for a match only use matches played before it, and there is a test for that.

## Results

Each season from 2016/17 to 2025/26 is predicted using only the seasons before it, 3,800 matches in total. Log loss measures how good the probabilities are, and lower is better.

| Model | Accuracy | Log loss |
|---|---|---|
| Class frequencies (how often home, draw and away happen) | 44.6% | 1.067 |
| ELO only | 54.2% | 0.974 |
| Goal model (ELO and shots on target) | 54.2% | 0.967 |
| Bookmaker (Bet365) | 55.6% | 0.953 |

ELO does almost all the work. Adding shots on target to a logistic regression with ELO improved log loss by 0.0048 ± 0.0027 (95% interval), with no real change in accuracy. The rest of the small gain comes from predicting goals instead of results. I also tested form over the last 5 matches, head-to-head record and rest days. None of them clearly helped, so the model doesn't use them.

To check the simulation, I predicted the final table in the same ten seasons with 160 matches played. The model missed by 5.5 points per team on average, against 6.9 if every team keeps its current points per match.

## The first version

The first version got 37.1% accuracy on 194 matches. Always guessing a home win would have got 38.7% on the same matches. I suspected several problems, such as data leakage and a test set that was too small, and used Claude to check and measure them. XGBoost also turned out to be overfitting. The old code and the list of what I changed are in [first_version](first_version).

## Limitations

- Home and away goals are treated as independent of each other.
- All old seasons count equally, even though football changes. The model expected too few goals in nine of the ten test seasons. The worst was 2023/24, with 2.71 expected and 3.28 scored per match.
- The 80% intervals for final points held the real result 78% of the time. They are probably too narrow because shot numbers are frozen during the simulation and today's ELO is treated as certain.
- The home advantage in ELO (60 points) is an assumption I haven't tested.
- The model doesn't know about injuries, transfers, new managers or European matches.

## What I learned

- A model can look better than it is if it sees information from the test period. That is why every number for a match now only uses earlier matches.
- Football data should be tested over time: train on past seasons, then predict the next one.
- When a model gives probabilities, log loss says more than accuracy, because it punishes being confident and wrong.
- A simple model can beat XGBoost when there isn't much data.
- Overfitting is easy to miss if you only look at training results. XGBoost got 98% right in training and 47% on new seasons.
- My football opinions need testing too. I thought rest days and head-to-head record would matter, but neither improved the predictions.

## How I used Claude

I picked the original features and spotted most of the issues in the first version before measuring them. When I went through it again, I dropped fixture difficulty, decided how promoted teams should start and chose which football ideas to test.

Claude wrote most of the code. It suggested the goal model and shots on target, and I kept them because they improved the results.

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
| `src/features.py` | ELO, shots on target and the ideas I tested |
| `src/evaluate.py` | Accuracy, log loss, calibration and testing season by season |
| `src/ideer.py` | Tests the football ideas |
| `src/maalmodell.py` | The goal model |
| `src/simuler.py` | Simulates the rest of the season |
| `src/sjekk_simulering.py` | Checks the simulation on ten old seasons |
| `src/figur.py` | Makes the table image |

Match data is from [football-data.co.uk](https://www.football-data.co.uk).
