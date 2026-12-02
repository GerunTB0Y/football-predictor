# Deployment Guide — Premier League Match Outcome Predictor

This guide walks you through publishing the Football Predictor Streamlit app
to **Streamlit Community Cloud** (free, no credit card required).

---

## Overview

| What | Detail |
|---|---|
| Hosting platform | Streamlit Community Cloud (free) |
| URL | `https://<your-app-name>.streamlit.app` |
| Source | GitHub repository |
| Python runtime | Automatically managed by Streamlit Cloud |
| Files committed to repo | `data/premier_league.csv`, `models/random_forest.joblib`, `models/preprocessor.joblib` |

---

## Prerequisites

- A **GitHub account** — [github.com](https://github.com)
- A **Streamlit Community Cloud account** — [share.streamlit.io](https://share.streamlit.io) (sign up with your GitHub account)

---

## Step 1 — Prepare the files locally

Make sure the pipeline has been run and the following files exist:

```
Football Predictor/
├── data/
│   └── premier_league.csv          ← must exist
├── models/
│   ├── random_forest.joblib        ← must exist
│   └── preprocessor.joblib         ← must exist
```

If they don't exist yet, run the pipeline in order:

```powershell
# From the tennis-predictor workspace root
.\venv\Scripts\python.exe "Football Predictor/data/download_data.py"
.\venv\Scripts\python.exe "Football Predictor/src/prepare_data.py"
.\venv\Scripts\python.exe "Football Predictor/src/train_model.py"
```

---

## Step 2 — Create a GitHub repository

1. Go to [github.com/new](https://github.com/new).
2. Name the repository, e.g. `football-predictor`.
3. Set it to **Public** (required for the free Streamlit Cloud tier).
4. Leave all other options at their defaults and click **Create repository**.

---

## Step 3 — Push the Football Predictor folder as the repo root

The repo root must look like this (Streamlit Cloud needs `app/streamlit_app.py` at a known path):

```
football-predictor/           ← GitHub repo root
├── .streamlit/
│   └── config.toml
├── app/
│   └── streamlit_app.py
├── data/
│   ├── premier_league.csv
│   ├── managers.csv
│   └── download_data.py
├── models/
│   ├── random_forest.joblib
│   ├── preprocessor.joblib
│   └── feature_names.joblib
├── src/
│   ├── __init__.py
│   ├── prepare_data.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   ├── interpret_model.py
│   └── predict.py
├── tests/
│   └── ...
├── requirements.txt
└── README.md
```

Open **PowerShell** and run the following from inside the `Football Predictor` folder:

```powershell
# Navigate into the Football Predictor directory
cd "c:\STUDY NOTES\tennis-predictor\Football Predictor"

# Initialise a new Git repo
git init

# Stage everything (models + data included)
git add .

# Initial commit
git commit -m "Initial commit — Football Predictor"

# Point to your new GitHub repo (replace YOUR_USERNAME and REPO_NAME)
git remote add origin https://github.com/YOUR_USERNAME/REPO_NAME.git

# Push
git branch -M main
git push -u origin main
```

> **Windows credential prompt**: If Git asks for credentials, sign in with your
> GitHub username and a **Personal Access Token** (not your password).
> Create one at: GitHub → Settings → Developer settings → Personal access tokens → Tokens (classic)
> → Generate new token → tick `repo` scope → copy the token and paste it as the password.

---

## Step 4 — Deploy on Streamlit Community Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **"New app"**.
3. Fill in the form:

   | Field | Value |
   |---|---|
   | Repository | `YOUR_USERNAME/football-predictor` |
   | Branch | `main` |
   | Main file path | `app/streamlit_app.py` |

4. Click **"Deploy!"**

Streamlit Cloud will:
- Clone your repo
- Install `requirements.txt` automatically
- Start the app — a public URL is shown when it is ready (usually 1–3 minutes)

---

## Step 5 — Share your app

Your app will be live at:

```
https://YOUR_USERNAME-football-predictor-app-streamlit-app-XXXXXX.streamlit.app
```

or a shorter URL you can customise in Streamlit Cloud settings.

---

## Updating the app

Any `git push` to the `main` branch triggers an automatic redeploy:

```powershell
# After making changes locally
git add .
git commit -m "Update model or UI"
git push
```

---

## Troubleshooting

### "Module not found: src.feature_engineering"
Streamlit Cloud runs `app/streamlit_app.py`. The `src/` folder is added to `sys.path`
at the top of the file — this works correctly when the repo root is the working directory.

### "FileNotFoundError: data/premier_league.csv"
Make sure `data/premier_league.csv` is committed and not in `.gitignore`.
Check with: `git ls-files data/premier_league.csv`

### "FileNotFoundError: models/random_forest.joblib"
Same as above — the joblib files must be committed.
Check with: `git ls-files models/`

### App is slow to load on first visit
Streamlit Community Cloud free tier "sleeps" apps after 7 days of inactivity.
The first visit after a sleep takes ~30 seconds to wake up.

### Model files are too large for GitHub
If you retrain with more data and the `.joblib` exceeds 100 MB, use
[Git LFS](https://git-lfs.github.com/):
```bash
git lfs install
git lfs track "models/*.joblib"
git add .gitattributes
git add models/
git commit -m "Add model files via LFS"
```

---

## Alternative: Deploy on Render (free Docker hosting)

If you prefer a non-Streamlit host, Render works well.

### Create a `Dockerfile` in the repo root:

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir -r requirements.txt
EXPOSE 8501
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

### Deploy:
1. Go to [render.com](https://render.com) → New → Web Service
2. Connect your GitHub repo
3. Set **Build Command**: `pip install -r requirements.txt`
4. Set **Start Command**: `streamlit run app/streamlit_app.py --server.port=$PORT --server.address=0.0.0.0`
5. Choose the free plan → Deploy

---

## File size reference

| File | Size | GitHub limit |
|---|---|---|
| `premier_league.csv` | ~162 KB | 100 MB max — fine |
| `random_forest.joblib` | ~5 MB | 100 MB max — fine |
| `preprocessor.joblib` | ~2 KB | 100 MB max — fine |
