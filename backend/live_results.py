"""Fast final scores for football, used ONLY to mark picks won/lost.

football-data.co.uk (our training data) is only refreshed about twice a week, so
Saturday's matches would stay "awaiting result" for days. ESPN's public scoreboards
have full-time scores within minutes, so we use them to grade picks that are still
open. The model itself still trains only on football-data.co.uk.

Team names differ between the two sources ("Man City" / "Manchester City"), so each
fixture is matched by league + date + fuzzy name similarity, and skipped (stays
pending, never guessed) when the match is not clear.
"""
from __future__ import annotations

import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from difflib import SequenceMatcher

import requests

SLUGS = {
    "E0": "eng.1", "E1": "eng.2", "E2": "eng.3", "E3": "eng.4", "EC": "eng.5",
    "SC0": "sco.1", "SC1": "sco.2", "SC2": "sco.3", "SC3": "sco.4",
    "D1": "ger.1", "D2": "ger.2", "I1": "ita.1", "I2": "ita.2",
    "SP1": "esp.1", "SP2": "esp.2", "F1": "fra.1", "F2": "fra.2",
    "N1": "ned.1", "B1": "bel.1", "P1": "por.1", "T1": "tur.1", "G1": "gre.1",
}
URL = "https://site.api.espn.com/apis/site/v2/sports/soccer/{}/scoreboard"

_ABBR = {"man": "manchester", "nott'm": "nottingham", "nottm": "nottingham", "sp": "sporting",
         "utd": "united", "st": "saint", "ath": "athletic", "atl": "atletico", "inter": "internazionale",
         "wolves": "wolverhampton", "brum": "birmingham", "qpr": "queens park rangers",
         "wednesday": "wednesday", "m'gladbach": "monchengladbach", "mgladbach": "monchengladbach"}
_PHRASES = {"paris sg": "paris saint germain", "hearts": "heart of midlothian", "la coruna": "deportivo la coruna",
            "buyuksehyr": "basaksehir", "inverness c": "inverness caledonian thistle"}
_STOP = {"fc", "cf", "afc", "sc", "ac", "as", "ssc", "fk", "sk", "bk", "if", "cd", "ud", "sd", "rc", "de", "the", "club",
         "1", "04", "05", "96", "1899", "1909", "1913", "ii", "fcv"}


def _norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower().replace("&", " and ")
    for a, b in _PHRASES.items():
        s = s.replace(a, b)
    toks = [_ABBR.get(t, t) for t in re.findall(r"[a-z0-9']+", s)]
    return " ".join(t for t in " ".join(toks).split() if t not in _STOP)


def _sim(a: str, b: str) -> float:
    na, nb = _norm(a), _norm(b)
    if not na or not nb:
        return 0.0
    ta, tb = set(na.split()), set(nb.split())
    if ta <= tb or tb <= ta:
        return 0.95
    return SequenceMatcher(None, na, nb).ratio()


def _scoreboard(task: tuple[str, str]) -> list[dict]:
    """Finished matches for one league on one day: [{home, away, hg, ag}]."""
    slug, day = task
    try:
        r = requests.get(URL.format(slug), params={"dates": day.replace("-", "")}, timeout=20)
        events = r.json().get("events", []) if r.status_code == 200 else []
    except (requests.RequestException, ValueError):
        return []
    out = []
    for e in events:
        try:
            comp = e["competitions"][0]
            if not e["status"]["type"].get("completed"):
                continue
            home = next(c for c in comp["competitors"] if c["homeAway"] == "home")
            away = next(c for c in comp["competitors"] if c["homeAway"] == "away")
            out.append(dict(home=home["team"]["displayName"], away=away["team"]["displayName"],
                            hg=int(home["score"]), ag=int(away["score"])))
        except (KeyError, StopIteration, ValueError, TypeError):
            continue
    return out


def fetch(open_matches: list[dict]) -> dict:
    """open_matches: fixtures still ungraded ({div, date, home, away}).

    Returns {(date, home, away): (home_goals, away_goals)} using OUR team names.
    """
    need = {(m["div"], m["date"]) for m in open_matches if m.get("div") in SLUGS}
    tasks = set()
    for div, d in need:
        nxt = (datetime.strptime(d, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")
        tasks |= {(SLUGS[div], d), (SLUGS[div], nxt)}
    tasks = sorted(tasks)
    with ThreadPoolExecutor(8) as ex:
        boards = dict(zip(tasks, ex.map(_scoreboard, tasks)))

    results = {}
    for m in open_matches:
        slug = SLUGS.get(m.get("div"))
        if not slug:
            continue
        nxt = (datetime.strptime(m["date"], "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")
        cands = boards.get((slug, m["date"]), []) + boards.get((slug, nxt), [])
        scored = sorted(((min(_sim(m["home"], c["home"]), _sim(m["away"], c["away"])), c) for c in cands),
                        key=lambda x: -x[0])
        if scored and scored[0][0] >= 0.6 and (len(scored) == 1 or scored[0][0] - scored[1][0] >= 0.1):
            c = scored[0][1]
            results[(m["date"], m["home"], m["away"])] = (c["hg"], c["ag"])
    return results
