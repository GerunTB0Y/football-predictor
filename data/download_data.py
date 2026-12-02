"""
Download real Premier League data
=================================
Builds the input files the pipeline and app use:

  data/premier_league.csv : every Premier League result since 2005/06
                            (source: football-data.co.uk)
  data/managers.csv       : every Premier League manager spell with start and
                            end dates (source: Wikipedia, "List of Premier
                            League managers")
  data/squads.csv         : current first-team squad of every club in the
                            latest season, with each player's detailed
                            position (source: Wikipedia club and player pages)

Usage:
    python data/download_data.py              # results + managers
    python data/download_data.py --results    # results only
    python data/download_data.py --managers   # managers only
    python data/download_data.py --squads     # squads only

Re-run it during the season to pick up new results and manager changes.
"""

import argparse
import io
import json
import pathlib
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent
RESULTS_CSV = ROOT / "premier_league.csv"
MANAGERS_CSV = ROOT / "managers.csv"
SQUADS_CSV = ROOT / "squads.csv"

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


def _fetch(url: str, retries: int = 6) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                                       "Accept-Encoding": "identity"})
            with urllib.request.urlopen(req, timeout=90) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if attempt == retries - 1:
                raise
            # Respect the server's "slow down" signal (HTTP 429), waiting longer each time
            wait = int(exc.headers.get("Retry-After") or 0) if exc.code == 429 else 0
            time.sleep(max(wait, 5 * 2 ** attempt))
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(5 * 2 ** attempt)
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


# ---------------------------------------------------------------------------
# Squads
# ---------------------------------------------------------------------------

# Wikipedia article for each club (project name -> article title)
CLUB_PAGES = {
    "Arsenal": "Arsenal F.C.", "Aston Villa": "Aston Villa F.C.", "Bournemouth": "AFC Bournemouth",
    "Brentford": "Brentford F.C.", "Brighton": "Brighton & Hove Albion F.C.", "Burnley": "Burnley F.C.",
    "Chelsea": "Chelsea F.C.", "Coventry": "Coventry City F.C.", "Crystal Palace": "Crystal Palace F.C.",
    "Everton": "Everton F.C.", "Fulham": "Fulham F.C.", "Hull": "Hull City A.F.C.",
    "Ipswich": "Ipswich Town F.C.", "Leeds United": "Leeds United F.C.", "Leicester City": "Leicester City F.C.",
    "Liverpool": "Liverpool F.C.", "Luton": "Luton Town F.C.", "Manchester City": "Manchester City F.C.",
    "Manchester United": "Manchester United F.C.", "Newcastle United": "Newcastle United F.C.",
    "Nottingham Forest": "Nottingham Forest F.C.", "Sheffield United": "Sheffield United F.C.",
    "Southampton": "Southampton F.C.", "Sunderland": "Sunderland A.F.C.",
    "Tottenham": "Tottenham Hotspur F.C.", "West Ham": "West Ham United F.C.",
    "Wolves": "Wolverhampton Wanderers F.C.",
}

API_URL = "https://en.wikipedia.org/w/api.php"

# Detailed roles, checked in the order they appear in a player's "position" text
_ROLE_WORDS = [
    ("GK", r"goalkeeper"),
    ("FB", r"(?:left|right|full|wing)[- ]?back"),
    ("CB", r"cent(?:re|er)[- ]?back|central defender|sweeper"),
    ("DM", r"defensive midfield"),
    ("AM", r"attacking midfield|playmaker"),
    ("W",  r"winger|wide midfield|(?:left|right) midfield"),
    ("ST", r"(?:centre|center)[- ]forward|striker|forward"),
    ("CM", r"midfielder"),
    ("CB", r"defender"),
]
_BROAD_TO_ROLE = {"GK": "GK", "DF": "CB", "MF": "CM", "FW": "ST"}


def _api(params: dict) -> dict:
    query = "&".join(f"{k}={urllib.parse.quote(str(v), safe='|')}" for k, v in params.items())
    return json.loads(_fetch(f"{API_URL}?{query}&format=json&formatversion=2"))


def _split_params(body: str) -> dict[str, str]:
    """Split 'a=1|b=[[x|y]]' on top-level '|' only."""
    parts, depth, cur = [], 0, ""
    for i, ch in enumerate(body):
        if body.startswith(("[[", "{{"), i):
            depth += 1
        elif body.startswith(("]]", "}}"), i):
            depth -= 1
        if ch == "|" and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    out = {}
    for p in parts:
        if "=" in p:
            k, v = p.split("=", 1)
            out[k.strip().lower()] = v.strip()
    return out


def _link(text: str) -> tuple[str, str]:
    """'[[Title|Shown]]' -> (title, shown)."""
    m = re.search(r"\[\[([^|\]]+)(?:\|([^\]]+))?\]\]", text)
    if not m:
        clean = re.sub(r"<[^>]+>|\{\{[^}]*\}\}", "", text).strip()
        return clean, clean
    return m.group(1).strip(), (m.group(2) or m.group(1)).strip()


def parse_first_team(wikitext: str) -> list[dict]:
    """Players in the first 'first-team squad' list (loans are a separate list)."""
    heading = re.search(r"=+\s*(?:First[- ]team squad|Current squad|First team|Players)\s*=+", wikitext, re.I)
    start = wikitext.lower().find("{{fs start", heading.start() if heading else 0)
    if start < 0:
        return []
    end = wikitext.lower().find("{{fs end", start)
    block = wikitext[start:end]
    players = []
    for m in re.finditer(r"\{\{\s*(?:Fs player|football squad player)\s*\|", block, re.I):
        depth, i = 2, m.end()
        while i < len(block) and depth:
            if block.startswith("{{", i):
                depth += 2; i += 2; continue
            if block.startswith("}}", i):
                depth -= 2; i += 2; continue
            i += 1
        p = _split_params(block[m.end():i - 2])
        if "name" not in p:
            continue
        title, shown = _link(p["name"])
        players.append({"No": p.get("no", ""), "Name": shown, "WikiTitle": title,
                        "Pos": p.get("pos", "").upper()[:2]})
    return players


def _infobox_details(wikitext: str, club_page: str) -> dict:
    """Detailed role, appearances for this club, and senior international caps."""
    field = lambda name: re.findall(rf"\|\s*{name}\s*=\s*([^\n]*)", wikitext)
    position = (field("position") or [""])[0]
    text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", position).lower()
    hits = []
    for role, pattern in _ROLE_WORDS:
        m = re.search(pattern, text)
        if m:
            hits.append((m.start(), role))
    roles = [r for _, r in sorted(hits)]
    seen = []
    for r in roles:
        if r not in seen:
            seen.append(r)

    def _int(s: str) -> int:
        m = re.match(r"\s*(\d+)", s or "")
        return int(m.group(1)) if m else 0

    club_caps = 0
    for idx, club in re.findall(r"\|\s*clubs(\d+)\s*=\s*([^\n]*)", wikitext):
        if club_page.split(" F.C.")[0].split(" A.F.C.")[0] in club and "→" not in club:
            club_caps += _int((re.findall(rf"\|\s*caps{idx}\s*=\s*([^\n]*)", wikitext) or ["0"])[0])
    int_caps = 0
    for idx, team in re.findall(r"\|\s*national_?team(\d+)\s*=\s*([^\n]*)", wikitext):
        if not re.search(r"under|u-?\d\d|olympic|\bb\b", team, re.I):
            int_caps += _int((re.findall(rf"\|\s*national_?caps{idx}\s*=\s*([^\n]*)", wikitext) or ["0"])[0])
    return {"Roles": "/".join(seen), "ClubCaps": club_caps, "IntCaps": int_caps}


def download_squads(clubs: list[str]) -> pd.DataFrame:
    rows = []
    for club in clubs:
        page = CLUB_PAGES.get(club)
        if not page:
            print(f"  {club}: no Wikipedia page configured, skipped")
            continue
        wikitext = _api({"action": "parse", "page": page, "prop": "wikitext", "redirects": 1})["parse"]["wikitext"]
        players = parse_first_team(wikitext)
        # Player articles in batches of 20 for detailed positions and appearances
        details: dict[str, dict] = {}
        titles = [p["WikiTitle"] for p in players]
        for i in range(0, len(titles), 20):
            data = _api({"action": "query", "prop": "revisions", "rvprop": "content", "rvslots": "main",
                         "redirects": 1, "titles": "|".join(titles[i:i + 20])})["query"]
            redirect = {r["from"]: r["to"] for r in data.get("redirects", [])}
            normal = {n["from"]: n["to"] for n in data.get("normalized", [])}
            by_title = {pg["title"]: pg for pg in data.get("pages", [])}
            for t in titles[i:i + 20]:
                key = redirect.get(normal.get(t, t), normal.get(t, t))
                pg = by_title.get(key, {})
                text = pg.get("revisions", [{}])[0].get("slots", {}).get("main", {}).get("content", "")
                details[t] = _infobox_details(text, page) if text else {}
            time.sleep(3)
        for p in players:
            d = details.get(p["WikiTitle"], {})
            roles = d.get("Roles") or _BROAD_TO_ROLE.get(p["Pos"], "CM")
            rows.append({"Club": club, **p, "Role": roles.split("/")[0], "Roles": roles,
                         "ClubCaps": d.get("ClubCaps", 0), "IntCaps": d.get("IntCaps", 0),
                         "Fetched": date.today().isoformat()})
        print(f"  {club}: {len(players)} players")
        time.sleep(3)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--results", action="store_true")
    parser.add_argument("--managers", action="store_true")
    parser.add_argument("--squads", action="store_true")
    args = parser.parse_args()
    both = not (args.results or args.managers or args.squads)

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

    if both or args.squads:
        print("Downloading current first-team squads from Wikipedia ...")
        results = pd.read_csv(RESULTS_CSV)
        current = sorted(results.loc[results["Season"] == results["Season"].max(), "HomeTeam"].unique())
        squads = download_squads(current)
        squads.to_csv(SQUADS_CSV, index=False)
        print(f"Saved {len(squads):,} players for {squads['Club'].nunique()} clubs to {SQUADS_CSV}")


if __name__ == "__main__":
    sys.exit(main())
