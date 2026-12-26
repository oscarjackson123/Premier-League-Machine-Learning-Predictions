# Roadmap and audit notes

Written 2026-11-15 so that work can continue from this file in a later session.
Owner: Oscar Jackson. Mentor/review sessions with Claude Code.

## Status

- **Phase 0 (git setup): done.** Local folder is a git repo tracking
  `origin/main`. `.venv` (Python 3.14), `requirements.txt`, `.gitignore`,
  `download_data.py` (tested: all 23 files byte-identical to the originals).
  `gh` is installed and set up as git credential helper.
- **Phase 1 (audit): done.** Results below. Re-run with
  `.venv/bin/python audit/audit.py` (about 30 s).
- **Phase 2 (roadmap): approved 2026-11-15.** Stages below.
- **Phase 3, stage 1: started.** `src/data.py`, `src/evaluate.py`,
  `tests/test_data.py`, `tests/test_evaluate.py` exist as skeletons with
  `TODO (Oscar)` markers. Tests fail with `NotImplementedError` until the
  TODOs are done, so CI is red until then. `model.py` is untouched and
  still the "before" state.

## Working rules (apply in every session)

- Never commit, push or delete without asking. Small, meaningful commits.
- Code looks student-written: Norwegian inline comments, simple structure,
  no docstrings, no over-engineering. README, commits and this file in English.
- Oscar writes the conceptually important code (evaluation, features, model).
  Claude scaffolds structure and boilerplate only, and reviews.
- Before each stage: explain plan and concepts. After each stage: 2–3 short
  check questions. Wrong answer means explain before moving on.
- Report only numbers actually computed. No manual adjustments to make
  results look right. Bookmaker odds are a baseline, never a feature.
- Git identity is set per-repo to the GitHub noreply address.

## Phase 1 audit results

Everything below is computed by `audit/audit.py`, which rebuilds the
`model.py` feature pipeline with a `lekkasje` (leakage) switch. With
`lekkasje=True` it reproduces `model.py` exactly (37.11 % on the same 194
matches).

### Where the project stood

The reported 37.1 % accuracy is measured on 194 matches (1 Jan to 24 May
2026, not the full 2025/26 season). Standard error is about 3.5 pp. Loading
the 90 matches that `on_bad_lines="skip"` silently drops moves the number
to 42.8 % with no other change. Keeping those matches out but using a
stable date sort, which only reorders same-day matches, gives 41.8 %. The
number is that fragile. Walk-forward over 10 seasons without
leakage, the model gets 47.3 % accuracy but log loss 1.26 against 1.07 for
a class-frequency baseline. It is heavily overfit (98 % train accuracy) and
badly calibrated. Logistic regression on ELO difference alone beats it on
every metric.

### Problems found

| Problem | Evidence | Severity | Fix | Concept |
|---|---|---|---|---|
| FDR leakage from the 2026 table | `model.py:53` builds `fdr_fallback` from points won in Jan to May 2026 (not the final 2025/26 table), which is exactly the test period, and applies it to all 8 650 matches. Removing FDR entirely leaves accuracy unchanged (42.8 %), log loss 1.335 to 1.320 | High in principle, small in effect | FDR from the previous season, or drop it | Target leakage, point-in-time correctness |
| ELO init from the whole dataset | `model.py:78` sums points over all 23 seasons incl. test. Arsenal starts at 1798, Luton 1304. Honest init (all 1500) alone moves the same split from 42.8 to 40.2 %, log loss 1.335 to 1.397. With honest FDR as well: 36.6 %, log loss 1.463 | High | All start 1500, k about 20, promoted teams get the mean of the relegated | Leakage via global statistics |
| k=2 makes ELO static | Median ELO range per team over 23 seasons: 49 points (k=20: 194). Rank correlation start vs end 0.977. With honest init, ELO barely separates teams | High | k about 20, choose k by walk-forward log loss | Hyperparameters chosen by predictive power |
| Train/serve skew on FDR | Meaning is inverted. Training: HomeFDR = home team's strength. Fixtures: HomeFDR = opponent's strength. corr(official HomeFDR, strength[home]) = -0.02, corr with strength[away] = 0.46. Arsenal-Coventry: training would give 5, fixture file gives 2 | High for the 2026/27 predictions | One FDR definition in both places, or drop | Training-serving skew, feature contracts |
| Split is not a season | Test = 194 matches, Jan to May 2026. README claims 2025/26 (380). SE about 3.5 pp | High | Walk-forward over seasons | Temporal validation, test-set power |
| Poor calibration | Own split: 100 matches with P(D) < 0.2 had 38 % draws. Walk-forward: P(H) in [0.8, 1.0) hits 64 %. Train accuracy 98.3 % | High | Regularise (max_depth 2–3, low learning rate, early stopping) or LogReg, then calibrate | Overfitting, reliability diagrams |
| Accuracy only | `model.py:213`. Beats always-home on accuracy (47.3 vs 44.6) but loses on log loss, Brier and RPS | High | Log loss + Brier + RPS + calibration + baselines | Proper scoring rules |
| README file names | README says `predictions_2027.csv`, repo has `fixture_predictions_2027.csv`, `model.py` writes `prediksjoner_2027.csv` and `simulert_tabell_2027.csv` | Low | Align names | Reproducibility |
| 90 matches silently dropped | 2003/04 and 2004/05 lose 45 each due to extra commas and `on_bad_lines="skip"` | Medium | Truncate rows to header length (see `les_sesong` in audit) | Data validation |
| `2027.csv` missing from repo | Fixed in commit `0f3432b` | – | – | Reproducibility |
| Coventry gets ELO 1500 | 34 of 44 teams end below 1500, so a promoted team with no history is rated mid-table | Medium | Promoted teams start at the mean of the relegated | New entities |
| Frozen features for 2026/27 | All 380 fixtures use form and ELO from May 2026. Round 38 gets the same features as round 1 | Medium | Predict one round at a time, or update ratings inside Monte Carlo | Prediction horizon |
| Small things | Monte Carlo has no seed, `weight` is always 1.0, "Confident" tick at P >= 0.80 hits 64 % | Low | Seed, remove, remove | Reproducibility |
| README reasoning | "Always-home is not useful" and "XGBoost gave consistently better accuracy" (measured on 194 matches, contradicted by walk-forward) | Medium | Rewrite after new evaluation | Honest reporting |

### Baselines, walk-forward 2016/17 to 2025/26, 3 800 matches, no leakage

| Model | Accuracy | Log loss | Brier | RPS |
|---|---|---|---|---|
| Class frequency (= always home) | 44.6 % | 1.067 | 0.645 | 0.233 |
| ELO-only, logreg, k=20 | 54.5 % | 0.973 | 0.577 | 0.200 |
| LogReg, current features, k=20 | 54.8 % | 0.973 | 0.578 | 0.200 |
| XGB as in model.py, k=2 | 47.3 % | 1.261 | 0.702 | 0.244 |
| XGB, current features, k=20 | 48.7 % | 1.197 | 0.675 | 0.232 |
| Bookmaker B365 | 55.6 % | 0.953 | 0.564 | 0.194 |
| Bookmaker Pinnacle | 55.4 % | 0.952 | 0.564 | 0.194 |

Lower is better for log loss, Brier and RPS. Pinnacle is missing for 170
matches in 2025/26; B365 is used there.

### Same split as model.py (194 matches, Jan to May 2026)

| Model | Accuracy | Log loss | Brier |
|---|---|---|---|
| model.py as is, with leakage | 37.1 % | 1.328 | 0.781 |
| Same model without leakage | 36.6 % | 1.463 | 0.824 |
| Always home | 38.7 % | | |
| B365 | 44.3 % | 1.061 | 0.642 |

### Data facts

- 23 seasons, 2003/04 to 2025/26, 380 matches each, 8 740 total.
- Odds columns: B365 in all seasons, Pinnacle (PS) from 2012/13, Avg/Max from 2019/20.
- `2026.csv` has a UTF-8 BOM in the header (first column reads as `ï»¿Div`).
- Team names: football-data uses "Man United" and "Tottenham"; the fixture
  file uses "Man Utd" and "Spurs". Coventry, Hull and Ipswich are in 2026/27;
  Coventry has no history in the data at all.
- Download: `https://www.football-data.co.uk/mmz4281/{yy}{yy+1}/E0.csv`,
  redirects once to `football-data.co.uk`. `urllib` fails on macOS
  python.org builds (SSL certs), hence `requests`.

## Phase 2 roadmap (approved)

Total 50 to 66 hours. Stages 1 to 3 are the core (about 35 h) and give a
repo that stands up in an interview on its own. The rest is prioritised
extras. Changes from Oscar's original plan: thin structure before
evaluation, honest LogReg baseline before Dixon-Coles, dashboard dropped,
API kept thin, tests and CI added, FDR decided by ablation.

**Order of work: 1 → 2 → 3 → 5 → 6 → 4.** The stage numbers below are
kept as names; the API and LLM stages come before the pipeline stage
because they are worth more per hour, and the pipeline is the easiest to
leave unfinished. Stage 3b (XGBoost tuning) was dropped on 2026-11-15.

### Stage 1: Structure, data loading, evaluation (10–12 h)

- Build: `src/data.py` (loader that keeps all 8 740 matches, season
  column, team-name mapping, asserts), `src/evaluate.py` (walk-forward,
  accuracy, log loss, Brier, RPS, calibration table), `tests/`, baselines
  (class frequency, bookmaker). Probability matrices are always in the
  order H, D, A. Do not use `sklearn.metrics.log_loss` (sorts classes
  alphabetically). GitHub Actions workflow that downloads the data and
  runs pytest on every push (`.github/workflows/tests.yml`).
- Learn: walk-forward validation, proper scoring rules, data validation,
  pytest, CI (tests run automatically on every push, so the repo never
  breaks without you seeing it).
- Done when: one command prints the walk-forward table for the baselines;
  no absolute paths; tests green locally and in CI (green badge in
  README); README results section replaced by the new table. The current
  `model.py` gets its row in the table in stage 2, once its features live
  in `src/`.
- Oscar writes: `evaluate.py`, the baselines, the loader, the tests.
  Claude scaffolds: folder structure, stubs, test skeleton, workflow file
  (done).

### Stage 2: Leak-free features and honest baseline model (8–10 h)

- Build: ELO without leakage (all start 1500, k chosen by walk-forward log
  loss, promoted teams start at the mean of the relegated), form features,
  LogReg on the features. Ablation table: remove one feature at a time and
  measure the change in log loss and RPS.
- **FDR decision by ablation.** Include a leak-free FDR (previous season's
  final rank, promoted teams = 1) in the ablation. If removing it does not
  hurt log loss, drop FDR entirely and delete `fdr_2027.csv` from the
  pipeline. If it helps, replace the manual CSV with the official FPL API:
  `https://fantasy.premierleague.com/api/fixtures/` gives
  `team_h_difficulty` and `team_a_difficulty` per fixture, and
  `bootstrap-static/` gives team strength ratings. Note that the API only
  covers the current season, so historical FDR for training still has to
  be reconstructed (previous-season rank, or an archived FPL dataset).
  Whichever definition is used must be the same in training and serving.
- Learn: point-in-time correctness, ablation, hyperparameter selection
  with temporal validation.
- Done when: a test proves that features for match i do not change if all
  matches after i are deleted. Walk-forward log loss below 0.973, which is
  what ELO-only logistic regression scored in the audit: the extra
  features must earn their place. Ablation table in README with the FDR
  decision written down.

### Stage 3: Goal model, Dixon-Coles (12–15 h)

- Build: Poisson regression with attack and defence parameter per team
  plus home advantage, time decay, Dixon-Coles low-score correction.
  H/D/A probabilities derived from the score distribution. Monte Carlo
  rewritten: sample scores, update ratings as the simulated season
  progresses, fixed seed.
- Learn: maximum likelihood with scipy, modelling goals instead of
  outcomes (fixes draw calibration), time weighting.
- Done when: Dixon-Coles beats or matches LogReg on RPS in walk-forward.
  Calibration table for P(D). Simulated table regenerated with seed.
- Oscar writes: likelihood and parametrisation. Claude scaffolds: the
  scipy optimisation loop if needed.

### Stage 5: API (4–6 h)

- Build: FastAPI with `/predict?home=&away=`, `/table`, `/teams/{team}`.
  Pydantic schemas. One test per endpoint. Mostly glue; keep it short
  because stage 6 uses these functions as tools.

### Stage 6: LLM explanation with tool use (10–15 h)

- Build: Claude API assistant with 3–4 tools over the model (prediction,
  team rating and form, feature contributions for a match, run
  simulation). Answers must be grounded in tool results. Eval set of 20
  questions with expected answers, measuring whether any number in the
  answer did not come from a tool. API key in `.env`, never in git.
- Why the model choice matters: Dixon-Coles parameters (attack 1.42,
  defence 0.81, home advantage 1.25) are an explanation. XGB has none
  without SHAP.
- Done when: demo transcript in README, eval pass rate reported, no keys
  in the repo.
- Use the Anthropic SDK directly, not LangChain. Tool use, not RAG: the
  data is structured.

### Stage 4: Pipeline (5–7 h, done last)

- Build: one command that downloads, builds features, trains and writes
  predictions for the next round. Optional weekly cron in GitHub Actions
  that regenerates predictions.
- Done when: a fresh clone runs the whole chain with two commands.

### Not worth the time at this level

MLflow / W&B (a results JSON is enough), Docker beyond one Dockerfile,
Kubernetes, feature stores, Airflow, deep learning on 8 740 rows, RAG or
vector databases, agent frameworks, bookmaker odds as an input feature.
