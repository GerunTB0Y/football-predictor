# Premier League Football Match Outcome Predictor

A machine-learning web application that predicts the probability of a **home win**, **draw**, or **away win** for any Premier League fixture. It is trained on every Premier League result since 2005/06 and its data updates itself every day.

---

## Problem Statement

Football results are hard to predict. Fans, journalists and coaches usually rely on gut feeling, media opinion or bookmakers' odds. Odds give a number but don't explain *why* one team is favoured. The information that matters is spread across many places: recent form, head-to-head history, team strength, manager changes, squad availability and tactics.

The specific problems are:

1. **No clear, explained prediction.** Most tools give a pick or odds without showing which pre-match factors lead to it.
2. **Information is scattered.** Results, manager records, squads and tactics sit on different websites, so comparing two teams takes a lot of manual work.
3. **Data goes out of date.** A prediction made from last month's data ignores current form, new managers and transfers.
4. **Team news isn't reflected.** Missing players affect a match, but simple predictors don't let users test "what if this player is out?"

**Objective:** build a web application that predicts the probability of a home win, draw or away win for any Premier League fixture. It must use only information known before kickoff, explain its prediction in plain language, show supporting statistics for fans, analysts and coaches, and keep its data current without manual work.

---

## Solution

**1. Real data, updated automatically**

- **Results:** every Premier League result since 2005/06 (over 8,100 matches) from [football-data.co.uk](https://www.football-data.co.uk/), including match statistics such as shots, corners and cards.
- **Managers:** every manager spell with start and end dates, from Wikipedia.
- **Squads:** current first-team squads with each player's position, club appearances and international caps, from Wikipedia.
- **Automatic updates:** a GitHub Actions workflow downloads new results and manager changes every day. Every week it also refreshes squads and retrains the model. Streamlit Cloud redeploys the website automatically (see [Automatic updates](#automatic-updates)).

**2. Pre-match features only (no data leakage)**

For each match, 21 features are calculated only from matches played *before* it:

- **Long-term strength:** Elo rating, and points and goal difference per game over the last 38 matches.
- **Recent form:** points and goal averages over the last 5 matches.
- **Context:** home and away record this season, head-to-head history and rest days.

**3. Machine learning model**

- **Model:** a Random Forest classifier, tuned with grid search on log loss so its probabilities are realistic rather than forced to be balanced.
- **Testing:** each later season is replayed using only earlier seasons for training. Averaged over 2021/22 to 2025/26, it predicts the right result about **53%** of the time, against **44%** for always picking the home team (see [Model accuracy](#model-accuracy)). Good public football models typically reach about 50–55%.
- **Manager features:** these were tested and did not improve accuracy, so the model leaves them out. They are still shown in the app for context.

**4. Interactive web application (Streamlit)**

- **Prediction overview:**
  - Win, draw and loss probabilities with a confidence label.
  - The most likely scoreline and the chance of 3 or more goals, from a Poisson goals model.
  - The model's accuracy, so users know how much to trust it.
  - A plain-language "Why this prediction" section.
- **Tabs for different users:**
  - *Form & stats* for fans.
  - *Analysts* for side-by-side statistics, goal trends and feature importance.
  - *Coaches* for manager records, tactics, formations, each manager's measured playing style and line-up changes.
  - *Squad*, which shows each team's starting XI on a pitch in the manager's usual formation, with the rest of the squad listed below.
- **"What if" team news:** users mark players as unavailable. The app brings in the best-fitting replacement and adjusts the prediction.
- **Design:** a dark theme with club colours, which also works on phones.

**5. Limitations**

- **Prediction accuracy:** football has a lot of randomness, and the model never predicts a draw, which is common for football models.
- **Data quality:** squads and manager data depend on Wikipedia's accuracy, and injuries must be entered by hand.
- **Starting XI:** the suggested XI is based on positions and experience, not the manager's actual team selection.
- **Missing-player adjustment:** this is a rule of thumb, not part of the trained model.

---

## Tech Stack

| Component | Library / service |
|---|---|
| Language | Python 3.14 |
| Data handling | pandas 3.1, NumPy 2.4 |
| Machine learning | scikit-learn 1.9.1 |
| Model serialisation | joblib 1.6 |
| Web UI | Streamlit 1.67 |
| Visualisation | matplotlib 3.11 |
| Testing | pytest |
| Data sources | football-data.co.uk (results), Wikipedia (managers, squads) |
| Automatic updates | GitHub Actions (scheduled workflow) |
| Hosting | Streamlit Community Cloud |

`requirements.txt` pins these **exact** versions. A saved scikit-learn model
only loads with the scikit-learn version that trained it, so GitHub Actions
(which retrains the model) and Streamlit Cloud (which loads it) must always
install the same versions. See [Troubleshooting](#troubleshooting) for how to
upgrade safely.

---

## Setup

### 1. Create and activate a virtual environment

Use **Python 3.14**, the same version as Streamlit Cloud and the GitHub Actions
job.

**Windows (PowerShell):**
```powershell
py -3.14 -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3.14 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Get the data

The repository already includes the data. To refresh it with the latest
results and manager changes, run:

```bash
python data/download_data.py
```

This downloads every Premier League result since 2005/06 from
[football-data.co.uk](https://www.football-data.co.uk/) into
`data/premier_league.csv`, and every Premier League manager spell from
Wikipedia's *List of Premier League managers* into `data/managers.csv`.
It also downloads each current club's first-team squad from its Wikipedia
page into `data/squads.csv`, with every player's detailed position, league
appearances for the club and international caps from their own Wikipedia
article (`--squads` refreshes only the squads; it takes a few minutes because
it pauses between requests). Then re-run Modules 1–4 below to retrain the model.

### Automatic updates

You don't need to run any of this by hand to keep the website current. The
GitHub Actions workflow in `.github/workflows/update-data.yml` does it:

| When | What it does |
|---|---|
| Every day, 06:00 UTC | Downloads the latest results and manager changes |
| Every Monday, 07:00 UTC | Also refreshes squads and retrains the model |

If anything changed it commits to `main`, and Streamlit Cloud redeploys the
app, so predictions use form, Elo and head-to-head up to the latest matchday.
The app notices the changed files and reloads them by itself, so no reboot is
needed for a data update. To run it now: GitHub → **Actions** → **Update
data** → **Run workflow** (tick "Also refresh squads and retrain the model" for
the full update).

The workflow uses Python 3.14 and installs `requirements.txt`, the same as
Streamlit Cloud, so the model it trains always loads on the website.

Because the workflow commits to `main`, run `git pull` before pushing your own
changes. Manager tactics (`data/manager_tactics.csv`) are still written by
hand: a new manager shows up automatically, but their formation and style
notes need a new row.

---

## Running the pipeline

Run each module in order.

### Module 1 — Data Preparation

Computes the pre-match features for every match (Elo rating, long-run points and goal difference, recent form, home/away record, head-to-head, rest days, plus the manager features), and writes chronological train / validation / hold-out CSV splits to `data/processed/`. Only complete seasons are split; the season in progress stays in the raw data for the app's current form. Takes about 3–4 minutes.

```bash
python src/prepare_data.py
```

### Module 2 — Feature Engineering

Builds and fits the preprocessing pipeline on the training split, transforms all three splits, and serialises the fitted pipeline to `models/preprocessor.joblib`.

```bash
python src/feature_engineering.py
```

### Module 3 — Model Training

Trains a Random Forest classifier (multiclass: H / D / A), tunes hyperparameters by log loss, replays the last 5 seasons to measure accuracy, and saves the final model to `models/random_forest.joblib`. The accuracy figures and the scikit-learn version used are written to `models/metrics.json`, which the app reads.

```bash
python src/train_model.py
```

### Module 4 — Model Interpretation

Computes Gini and permutation feature importance, prints a comparison table, and saves a side-by-side bar chart to `models/feature_importance.png`.

```bash
python src/interpret_model.py
```

### Module 5 — Live Prediction Challenge

Runs the trained model against selected hold-out fixtures and reports predicted vs. actual outcomes.

```bash
python src/predict.py
```

---

## Running the web UI

```bash
streamlit run app/streamlit_app.py
```

Open your browser at `http://localhost:8501`. Pick the home and away teams in the sidebar, then click **Predict outcome** to see win / draw / loss probabilities, the likely score, the reasons, and the Form & stats, Analysts, Coaches and Squad tabs.

---

## Running tests

pytest is not in `requirements.txt` (the website doesn't need it), so install it first:

```bash
pip install pytest
pytest tests/
```

All tests must pass before proceeding to the Streamlit demo.

---

## Key design decisions

- **No betting odds as features** — excluded to avoid data leakage and market-price bias.
- **No team names as model features** — only statistical features derived from recent history are used; names appear in the UI only.
- **Chronological split** — training < validation < hold-out by season; no random shuffling across time boundaries. Only complete seasons are used for training and testing.
- **Pre-match only features** — Elo, form, home/away record, H2H and rest days are computed strictly from matches that occurred *before* the fixture being predicted.
- **Three-class target** — H (home win), D (draw), A (away win). The model outputs a probability for each, tuned on log loss rather than forced class balance, so the probabilities stay realistic.
- **Pinned package versions** — GitHub Actions retrains the model and Streamlit Cloud loads it, so both install the exact versions in `requirements.txt`.

---

## Project structure

```
Football Predictor/
├── .github/workflows/
│   └── update-data.yml              # Daily data update + weekly retrain (GitHub Actions)
├── .streamlit/
│   └── config.toml                  # Dark theme for the web app
├── app/
│   └── streamlit_app.py             # Module 6 — web UI
├── assets/
│   ├── README.md                    # How to add your own club logos and player photos
│   ├── FILENAMES.md                 # Exact image file name for every club and player
│   ├── logos/                       # Optional club logos (you add these)
│   └── players/                     # Optional player photos (you add these)
├── data/
│   ├── premier_league.csv           # Real results since 2005/06 (football-data.co.uk)
│   ├── managers.csv                 # Manager spells with dates (Wikipedia)
│   ├── squads.csv                   # Current first-team squads (Wikipedia)
│   ├── manager_tactics.csv          # Managers' usual formation and style (hand-written)
│   ├── download_data.py             # Downloads/refreshes the results, managers and squads
│   ├── create_sample_dataset.py     # Old synthetic dataset generator (no longer used)
│   └── processed/                   # Generated CSV splits (not committed)
├── models/                          # Committed so the website can load them
│   ├── random_forest.joblib         # Trained model
│   ├── preprocessor.joblib          # Fitted preprocessing pipeline
│   ├── feature_names.joblib         # Feature order the model expects
│   ├── metrics.json                 # Accuracy figures + scikit-learn version
│   └── feature_importance.png       # Feature-importance chart shown in the app
├── src/
│   ├── prepare_data.py              # Module 1 — data preparation & feature computation
│   ├── feature_engineering.py       # Module 2 — preprocessing pipeline
│   ├── train_model.py               # Module 3 — model training & hyperparameter tuning
│   ├── interpret_model.py           # Module 4 — feature importance
│   └── predict.py                   # Module 5 — live prediction challenge
├── tests/
│   ├── test_prepare_data.py
│   ├── test_feature_engineering.py
│   └── test_predict.py
├── requirements.txt                 # Exact package versions (see Tech Stack)
├── DEPLOY.md                        # Deploying to Streamlit Community Cloud
└── README.md
```

---

## Feature set

| Feature | Description |
|---|---|
| `home_form` | Home team points from last 5 matches (0–15) |
| `away_form` | Away team points from last 5 matches (0–15) |
| `form_diff` | `home_form − away_form` |
| `home_home_record` | Home team's home win rate this season |
| `away_away_record` | Away team's away win rate this season |
| `h2h_home_wins` | Head-to-head: fraction of recent meetings won by home team |
| `h2h_draws` | Head-to-head: fraction of recent meetings ending in a draw |
| `home_rest_days` | Days since home team's last match |
| `away_rest_days` | Days since away team's last match |
| `rest_diff` | `home_rest_days − away_rest_days` |
| `home_goals_scored_avg` | Home team average goals scored (last 5) |
| `home_goals_conceded_avg` | Home team average goals conceded (last 5) |
| `away_goals_scored_avg` | Away team average goals scored (last 5) |
| `away_goals_conceded_avg` | Away team average goals conceded (last 5) |
| `home_elo` / `away_elo` | Elo rating of each team before the match |
| `elo_diff` | `home_elo + home advantage − away_elo` |
| `home_ppg_long` / `away_ppg_long` | Points per game over the last 38 matches |
| `home_gd_long` / `away_gd_long` | Goal difference per game over the last 38 matches |

## Model accuracy

Tested by replaying recent seasons: for each season, the model is trained only
on earlier seasons and then predicts every match of that season.

| Season | Model | Always pick "home win" |
|---|---|---|
| 2021/22 | 54.6% | 42.7% |
| 2022/23 | 54.6% | 48.3% |
| 2023/24 | 57.3% | 45.9% |
| 2024/25 | 51.7% | 40.9% |
| 2025/26 | 48.7% | 42.6% |
| **Average** | **53.4%** | **44.1%** |

*Measured December 2026.* The model is retrained every week, and each
retrain moves these figures by a few tenths of a percent. The app's
"Model accuracy" card always shows the current model's figures, read from
`models/metrics.json`.

2025/26 was a hard season to predict (27% draws, and the model never predicts
a draw). Good public football models typically reach about 50–55%.

The current season (2026/27) is in the data so the app can use current form,
but it is not used for training or testing until it is complete.

### Manager features (tested, not used)

`prepare_data.py` also computes manager features: games in charge at the club,
a "new manager" flag (fewer than 10 games), the manager's points per game at
the club, and their total Premier League experience. Tested over 7 seasons
(2019/20–2025/26) they did **not** improve accuracy (52.6% with them vs 52.8%
without, within noise), because the Elo rating already reflects how a team is
doing under its current manager. So the model does not use them; the app shows
them on the Coaches tab for context.

### Manager tactics (shown in the app, not used by the model)

- **Usual formation and style**: `data/manager_tactics.csv` lists each current
  manager's usual formation, an alternative, a short style description and a
  confidence level. It is written by hand from public coverage of their
  careers (there is no free match-by-match formation data), so edit it when a
  manager changes or a description is wrong. The Squad tab draws each team's
  line-up in its manager's usual formation.
- **Measured style**: shots, shots on target, shots conceded, corners, fouls,
  cards and goals per game under the current manager, compared with the league
  average over the last three seasons (from the match statistics in
  `data/premier_league.csv`). Shown once a manager has at least 5 league games.

### Squads and starting XI

The Squad tab uses the real current squads in `data/squads.csv`. It suggests a
starting XI by fitting players to the formation's positions (goalkeeper,
centre-back, full-back, wing-back, holding, central and attacking midfielder,
winger, striker), preferring the more established player (appearances for the
club plus international caps). Wikipedia does not say who actually starts, so
the formation and XI can be changed. Injuries are not in the data: mark
unavailable players and the best-fitting available player replaces each one.

---

## Troubleshooting

**The website shows a `TypeError` from `sklearn.tree._tree.Tree.__cinit__`
while loading `random_forest.joblib`** (or the message "The prediction model
couldn't be loaded"). The model was saved by a different scikit-learn version
from the one installed on Streamlit Cloud. Check that `requirements.txt` still
pins exact versions (`==`, not `>=`), then reboot the app on Streamlit Cloud
(**Manage app → ⋮ → Reboot app**) so it reinstalls them. `models/metrics.json`
records which scikit-learn version trained the current model.

**Upgrading a package** (for example a newer scikit-learn):

1. Change the version in `requirements.txt` and push it. Streamlit Cloud
   reinstalls its packages whenever this file changes.
2. In GitHub → **Actions** → **Update data** → **Run workflow**, tick "Also
   refresh squads and retrain the model", so the model is retrained with the
   new version straight away.

**`ImportError: cannot import name ...` after an update.** The app reloads the
`src/` modules on every run, so this should not happen any more; if it does,
reboot the app once.

**Your own `git push` is rejected.** The update workflow commits to `main`
every day. Run `git pull` first, then push again.
