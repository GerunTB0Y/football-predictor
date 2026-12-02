"""
Download real Premier League data
=================================
Builds the two input files the pipeline uses:

  data/premier_league.csv : every Premier League result since 2005/06
                            (source: football-data.co.uk)
  data/managers.csv       : every Premier League manager spell with start and
                            end dates (source: Wikipedia, "List of Premier
                            League managers")

Usage:
    python data/download_data.py              # results + managers
    python data/download_data.py --results    # results only
    python data/download_data.py --managers   # managers only

Re-run it during the season to pick up new results and manager changes.
"""

import argparse
import io
import json
import pathlib
import re
import sys
import time
import urllib.request
from datetime import date

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent
RESULTS_CSV = ROOT / "premier_league.csv"
MANAGERS_CSV = ROOT / "managers.csv"

FIRST_SEASON = 2005           # 2005/06
RESULTS_URL = "https://football-data.co.uk/mmz4281/{code}/E0.csv"
MANAGERS_URL = (
    "https://en.wikipedia.org/w/api.php?action=parse&page=List_of_Premier_League_managers"
    "&prop=wikitext&format=json&formatversion=2"
)
USER_AGENT = "football-predictor-data-script/1.0"

# Match statistics kept for the managers' playing-style profiles
# (H = home team, A = away team): shots, shots on target, fouls, corners,
# yellow and red cards. Not used by the prediction model.
MATCH_STATS = ("HS", "AS", "HST", "AST", "HF", "AF", "HC", "AC", "HY", "AY", "HR", "AR")

# football-data.co.uk short names -> names used across this project
TEAM_NAMES = {
    "Man City": "Manchester City",
    "Man United": "Manchester United",
    "Newcastle": "Newcastle United",
    "Nott'm Forest": "Nottingham Forest",
    "Leeds": "Leeds United",
    "Leicester": "Leicester City",
}

# Wikipedia club names -> project names (anything not listed is used as-is)
WIKI_CLUBS = {
    "AFC Bournemouth": "Bournemouth",
    "Brighton & Hove Albion": "Brighton",
    "Tottenham Hotspur": "Tottenham",
    "West Ham United": "West Ham",
    "Wolverhampton Wanderers": "Wolves",
    "West Bromwich Albion": "West Brom",
    "Queens Park Rangers": "QPR",
    "Hull City": "Hull",
    "Ipswich Town": "Ipswich",
    "Coventry City": "Coventry",
    "Luton Town": "Luton",
    "Norwich City": "Norwich",
    "Stoke City": "Stoke",
    "Swansea City": "Swansea",
    "Cardiff City": "Cardiff",
    "Huddersfield Town": "Huddersfield",
    "Wigan Athletic": "Wigan",
    "Bolton Wanderers": "Bolton",
    "Blackburn Rovers": "Blackburn",
    "Birmingham City": "Birmingham",
    "Charlton Athletic": "Charlton",
    "Derby County": "Derby",
}


def _fetch(url: str, retries: int = 3) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=90) as resp:
                return resp.read()
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(3)
    raise RuntimeError("unreachable")


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

def download_results() -> pd.DataFrame:
    today = date.today()
    last_season = today.year if today.month >= 8 else today.year - 1
    frames = []
    for start in range(FIRST_SEASON, last_season + 1):
        code = f"{start % 100:02d}{(start + 1) % 100:02d}"
        try:
            raw = _fetch(RESULTS_URL.format(code=code))
        except Exception as exc:  # the newest season may not exist yet
            print(f"  {start}/{(start + 1) % 100:02d}: skipped ({exc})")
            continue
        df = pd.read_csv(io.BytesIO(raw), encoding="latin-1",
                         usecols=lambda c: c in ("Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR",
                                                 *MATCH_STATS))
        df = df.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"])
        df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
        df["Season"] = start
        frames.append(df)
        print(f"  {start}/{(start + 1) % 100:02d}: {len(df)} matches")

    out = pd.concat(frames, ignore_index=True)
    for col in ("HomeTeam", "AwayTeam"):
        out[col] = out[col].replace(TEAM_NAMES)
    out["FTHG"] = out["FTHG"].astype(int)
    out["FTAG"] = out["FTAG"].astype(int)
    stats = [c for c in MATCH_STATS if c in out.columns]
    out = out[["Season", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", *stats]]
    return out.sort_values(["Date", "HomeTeam"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Managers
# ---------------------------------------------------------------------------

_DTS = re.compile(r"\{\{dts\|(?:format=dmy\|)?(\d{4})\|(\d{1,2})\|(\d{1,2})")


def _manager_name(cell: str) -> str:
    m = re.search(r"\{\{sortname\|([^|}]+)\|([^|}]+)", cell)
    if m:
        return f"{m.group(1).strip()} {m.group(2).strip()}"
    m = re.search(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", cell)
    if m:
        return m.group(1).strip()
    return re.sub(r"[{}|!\[\]]|scope=\"row\"|style=\"[^\"]*\"", "", cell).strip()


def _club_name(cell: str) -> str:
    m = re.search(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", cell)
    name = m.group(1).strip() if m else cell.strip("| ")
    return WIKI_CLUBS.get(name, name)


def download_managers() -> pd.DataFrame:
    wikitext = json.loads(_fetch(MANAGERS_URL))["parse"]["wikitext"]
    table = wikitext[wikitext.index('class="wikitable sortable'):]
    table = table[: table.index("\n|}")]

    rows = []
    for block in table.split("\n|-")[1:]:
        lines = [ln for ln in block.strip().split("\n") if ln.strip()]
        if len(lines) < 5 or not lines[0].lstrip().startswith("!"):
            continue
        name_cell, _nat, club_cell, from_cell, until_cell = lines[:5]
        start = _DTS.search(from_cell)
        if not start:
            continue
        end = _DTS.search(until_cell)
        rows.append({
            "Manager": _manager_name(name_cell),
            "Club": _club_name(club_cell),
            "From": date(*map(int, start.groups())).isoformat(),
            "Until": date(*map(int, end.groups())).isoformat() if end else "",
            "Caretaker": "double dagger" in name_cell,
        })
    return pd.DataFrame(rows).sort_values(["Club", "From"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--results", action="store_true")
    parser.add_argument("--managers", action="store_true")
    args = parser.parse_args()
    both = not (args.results or args.managers)

    if both or args.results:
        print("Downloading results from football-data.co.uk ...")
        results = download_results()
        results.to_csv(RESULTS_CSV, index=False)
        print(f"Saved {len(results):,} matches to {RESULTS_CSV}")

    if both or args.managers:
        print("Downloading manager history from Wikipedia ...")
        managers = download_managers()
        managers.to_csv(MANAGERS_CSV, index=False)
        print(f"Saved {len(managers):,} manager spells to {MANAGERS_CSV}")


if __name__ == "__main__":
    sys.exit(main())
