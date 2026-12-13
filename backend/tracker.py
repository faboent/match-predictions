"""Live record: lock each pick before kick-off, then mark it won/lost once the result is known.

A pick is only logged while its match has not started, and is never changed after kick-off, so the
record cannot be edited with hindsight. Settled entries are kept forever.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from data import ROOT

LOG = ROOT / "data" / "prediction_log.json"
KEEP_PAST_DAYS = 21     # how many days of settled picks stay visible on the site
VOID_AFTER_DAYS = 10    # no result after this long (postponed/abandoned) -> void, not counted


def football_hit(m: str, hg: int, ag: int) -> bool:
    t = hg + ag
    return {
        "H": hg > ag, "D": hg == ag, "A": hg < ag, "1X": hg >= ag, "X2": hg <= ag, "12": hg != ag,
        "O1.5": t >= 2, "U1.5": t < 2, "O2.5": t >= 3, "U2.5": t < 3, "O3.5": t >= 4, "U3.5": t < 4,
        "BTTS": hg > 0 and ag > 0, "NoBTTS": not (hg > 0 and ag > 0),
    }[m]


def basketball_hit(m: str, hp: int, ap: int) -> bool:
    return {"H": hp > ap, "A": ap > hp}[m]


HIT = {"football": football_hit, "basketball": basketball_hit}


def total_hit(market: str, total: int) -> bool:
    """market looks like 'O:215.5' or 'U:215.5' (alternative total-points lines are always x.5, so no pushes)."""
    side, line = market.split(":")
    return total > float(line) if side == "O" else total < float(line)


def _key(sport: str, f: dict) -> str:
    return f"{sport}|{f['date']}|{f['home']}|{f['away']}"


def _load() -> dict:
    return json.loads(LOG.read_text()) if LOG.exists() else {}


def _save(log: dict) -> None:
    LOG.write_text(json.dumps(log, indent=1, default=float))


def _started(sport: str, f: dict, now: datetime) -> bool:
    """True if kick-off has (or may have) passed. Football times are local UK, so keep a 1h safety buffer."""
    if sport == "basketball" and f.get("kickoff_utc"):
        return now >= datetime.fromisoformat(f["kickoff_utc"])
    if f.get("time"):
        kick = datetime.fromisoformat(f"{f['date']}T{f['time']}").replace(tzinfo=timezone.utc)
        return now >= kick - timedelta(hours=1)
    return f["date"] <= now.strftime("%Y-%m-%d")


def _grade(sport: str, f: dict, hg: int, ag: int) -> dict:
    hit = HIT[sport]
    res = {"score": f"{hg}-{ag}", "status": None, "alts": [], "total": None}
    if f.get("pick"):
        res["status"] = "won" if hit(f["pick"]["market"], hg, ag) else "lost"
        res["alts"] = [("won" if hit(a["market"], hg, ag) else "lost") for a in f.get("alternatives", [])]
    if f.get("total_pick"):
        res["total"] = "won" if total_hit(f["total_pick"]["market"], hg + ag) else "lost"
    return res


def open_matches(sport: str, now: datetime | None = None) -> list[dict]:
    """Logged picks with no result yet whose match day has begun (candidates for a faster results source)."""
    today = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%d")
    return [e["fixture"] for e in _load().values()
            if e["sport"] == sport and not e.get("result") and e["fixture"]["date"] <= today]


def update(sport: str, fixtures: list[dict], results: dict, now: datetime | None = None):
    """results: {(date 'YYYY-MM-DD', home, away): (home_score, away_score)}.

    Returns (fixtures annotated with `result`, plus recent settled picks that dropped off the feed, live_record).
    """
    now = now or datetime.now(timezone.utc)
    today = now.strftime("%Y-%m-%d")
    log = _load()

    # 1. lock in picks for matches that have not started yet
    for f in fixtures:
        k = _key(sport, f)
        e = log.get(k)
        if e and e.get("result"):
            continue
        if _started(sport, f, now):
            continue
        if f.get("pick") or f.get("total_pick"):
            log[k] = {"sport": sport, "date": f["date"], "logged_at": now.isoformat(timespec="seconds"), "fixture": f, "result": None}
        elif e:
            del log[k]  # the pick disappeared before kick-off (e.g. updated odds) -> no longer a pick

    # 2. settle whatever has a result
    for k, e in log.items():
        if e["sport"] != sport or e.get("result"):
            continue
        f = e["fixture"]
        sc = results.get((f["date"], f["home"], f["away"]))
        if sc is not None:
            e["result"] = _grade(sport, f, int(sc[0]), int(sc[1]))
        elif f["date"] < (now - timedelta(days=VOID_AFTER_DAYS)).strftime("%Y-%m-%d"):
            e["result"] = {"score": None, "status": "void", "alts": [], "total": None}
    _save(log)

    # 3. annotate the live feed and append recent settled picks no longer in it
    mine = {k: e for k, e in log.items() if e["sport"] == sport}
    seen, out = set(), []
    for f in fixtures:
        k = _key(sport, f)
        seen.add(k)
        e = mine.get(k)
        f = dict(e["fixture"]) if e else dict(f)   # a tracked pick always shows exactly what was locked in
        if e:
            f["tracked"] = True
            f["result"] = e["result"]
            if e["result"]:
                for a, s in zip(f.get("alternatives", []), e["result"]["alts"]):
                    a["status"] = s
        out.append(f)
    cutoff = (now - timedelta(days=KEEP_PAST_DAYS)).strftime("%Y-%m-%d")
    for k, e in mine.items():
        if k in seen or e["date"] < cutoff:
            continue
        f = dict(e["fixture"])
        f["tracked"], f["result"] = True, e["result"]
        if e["result"]:
            for a, s in zip(f.get("alternatives", []), e["result"]["alts"]):
                a["status"] = s
        out.append(f)
    out.sort(key=lambda f: (f["date"], f.get("kickoff_utc") or f.get("time") or ""))

    # 4. live record (all-time for this sport)
    settled = [e for e in mine.values() if e["result"] and e["result"].get("status") in ("won", "lost")]
    tot_settled = [e for e in mine.values() if e["result"] and e["result"].get("total") in ("won", "lost")]
    pending = [e for e in mine.values() if not e["result"]]

    def stat(es):
        n = len(es)
        w = sum(1 for e in es if e["result"]["status"] == "won")
        return {"n": n, "won": w, "rate": round(w / n, 3) if n else None}

    live = {
        "since": min((e["logged_at"][:10] for e in mine.values()), default=today),
        "settled": stat(settled)["n"], "won": stat(settled)["won"], "rate": stat(settled)["rate"],
        "pending": len(pending),
        "by_tier": {t: stat([e for e in settled if e["fixture"]["pick"]["tier"] == t]) for t in ("strong", "solid", "lean")},
        "total": {"settled": len(tot_settled), "won": sum(1 for e in tot_settled if e["result"]["total"] == "won"),
                  "rate": round(sum(1 for e in tot_settled if e["result"]["total"] == "won") / len(tot_settled), 3) if tot_settled else None,
                  "avg_predicted": round(sum(e["fixture"]["total_pick"]["p"] for e in tot_settled) / len(tot_settled), 3) if tot_settled else None},
        "avg_predicted": round(sum(e["fixture"]["pick"]["p"] for e in settled) / len(settled), 3) if settled else None,
    }
    return out, live
