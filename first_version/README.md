# First version

My first attempt, from the summer of 2026. The current model doesn't use it. I kept it to show what changed.

`model.py` was mostly written by Claude. It is unchanged, so it still has the file paths from my own computer and won't run as it is. It got 37.1% accuracy on 194 matches, where always guessing a home win gets 38.7%.

`audit.py` was written by Claude to measure how much each issue mattered. It builds the same features and model, but also includes 90 matches that `model.py` lost when loading the files. That gives 42.8% on the same 194 matches, which shows how unstable such a small test is. Run it from the project folder with `python first_version/audit.py`.

| Issue | What I did about it |
|---|---|
| ELO started from points in the whole dataset, including the test period | ELO now only uses matches that have already been played |
| Fixture difficulty (FDR) came from the test period, and meant something different in training than in prediction | Removed it |
| Tested on 194 matches, although the README said a full season | Test on ten full seasons, 3,800 matches |
| XGBoost got 98% right in training and 47% on new seasons | Replaced it with a simpler goal model |
| Only measured accuracy | Added log loss, calibration and comparison with bookmaker odds |
| ELO barely moved from its starting value | Tested different settings on older seasons and picked the best |
| 90 matches from 2003 to 2005 were dropped when loading the files | Fixed the loader and added a test for it |
| Every 2026/27 match used form from May 2026 | Start from the current table and update ELO during the simulation |

The two prediction files are what this version produced for 2026/27. They have the issues above, so don't trust them.
