# Plan — Push Football Predictor to GitHub

## Overview

Push the `Football Predictor` project to a new public GitHub repository so the
code, generated dataset, and trained model files are version-controlled and
shareable. Streamlit Community Cloud deployment is out of scope for now.

The `Football Predictor` folder becomes the **root** of its own dedicated GitHub
repo (not a subfolder of the tennis-predictor workspace).

---

## Sub-Task 1 — Fix `.gitignore` and generate required files

**Intent**
The current `.gitignore` is misnamed (`gitignore.txt`) and would exclude the
trained model files that must be committed. This sub-task corrects the ignore
rules and runs the pipeline to produce the CSV dataset and `.joblib` models.

**Expected Outcomes**
- A valid `.gitignore` file exists in `Football Predictor/`
- `models/*.joblib` is NOT in `.gitignore` (models must be committed)
- `data/premier_league.csv` exists
- `models/random_forest.joblib` exists
- `models/preprocessor.joblib` exists
- `models/feature_names.joblib` exists

**Todo List**
1. Rename `gitignore.txt` to `.gitignore`
2. Remove the `models/*.joblib` and `models/*.pkl` lines from `.gitignore`
   (keep all other ignore rules)
3. Run the data generator:
   `python "Football Predictor/data/create_sample_dataset.py"`
4. Run data preparation:
   `python "Football Predictor/src/prepare_data.py"`
5. Run feature engineering:
   `python "Football Predictor/src/feature_engineering.py"`
6. Run model training:
   `python "Football Predictor/src/train_model.py"`
7. Verify all three `.joblib` files exist under `Football Predictor/models/`

**Relevant Context**
- Generator script: `Football Predictor/data/create_sample_dataset.py`
- Training script: `Football Predictor/src/train_model.py`
- Current bad gitignore: `Football Predictor/gitignore.txt`

**Status:** [ ] pending

---

## Sub-Task 2 — Initialise a local Git repository

**Intent**
Create a standalone Git repository rooted at `Football Predictor/` so it can be
pushed as an independent GitHub repo (not nested inside tennis-predictor).

**Expected Outcomes**
- `Football Predictor/.git/` directory exists
- All project files are staged and committed in one initial commit
- `git status` shows a clean working tree

**Todo List**
1. Open PowerShell and navigate into the folder:
   `cd "c:\STUDY NOTES\tennis-predictor\Football Predictor"`
2. Initialise git: `git init`
3. Stage all files: `git add .`
4. Confirm staged files look correct: `git status`
5. Create the initial commit:
   `git commit -m "Initial commit — Football Predictor"`

**Relevant Context**
- Working directory for all git commands: `Football Predictor/`
- `.gitignore` (fixed in Sub-Task 1) controls what is excluded

**Status:** [ ] pending

---

## Sub-Task 3 — Create GitHub repo and push

**Intent**
Create a new public GitHub repository and push the local commits to it.

**Expected Outcomes**
- A public GitHub repo exists at `https://github.com/YOUR_USERNAME/football-predictor`
- All files (including `data/premier_league.csv` and `models/*.joblib`) are
  visible in the repo
- `git log` on the remote matches the local commit

**Todo List**
1. Go to https://github.com/new
2. Name the repo `football-predictor`
3. Set visibility to **Public**
4. Leave all other options at their defaults — do NOT add a README, .gitignore,
   or licence (they would conflict with the local commit)
5. Click **Create repository**
6. Back in PowerShell (still inside `Football Predictor/`), add the remote:
   `git remote add origin https://github.com/YOUR_USERNAME/football-predictor.git`
7. Rename the branch to main: `git branch -M main`
8. Push: `git push -u origin main`
9. If prompted for credentials, use your GitHub username and a Personal Access
   Token (PAT) as the password — create one at:
   GitHub → Settings → Developer settings → Personal access tokens → Tokens (classic)
   → Generate new token → tick `repo` scope → copy and paste as the password

**Relevant Context**
- GitHub credential docs: https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/creating-a-personal-access-token
- File size reference: `premier_league.csv` ~162 KB, `random_forest.joblib` ~5 MB — both well under GitHub's 100 MB limit

**Status:** [ ] pending

---

## Notes

- The tennis-predictor workspace root is unaffected — only `Football Predictor/`
  gets its own git repo.
- If you later want to deploy on Streamlit Community Cloud, follow `DEPLOY.md`
  Step 4 — the GitHub repo produced here is already the correct format.
