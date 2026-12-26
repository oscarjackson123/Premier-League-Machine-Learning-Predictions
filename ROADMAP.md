# Roadmap

## Next: publish the prediction

After round 19 is played and before round 20 starts:

1. Download the new results with `python download_data.py`
2. Run `python -m src.simuler` and `python -m src.figur`
3. Commit the prediction file with its date
4. Put the figure at the top of the README

In May, compare the prediction with the real table.

## Ideas for later

- Let recent seasons count more than old ones when training the goal model
- Expected goals (xG), if I find data for earlier seasons
- European matches, to test properly if tired teams do worse
