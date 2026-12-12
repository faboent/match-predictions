"""NBA pipeline (free data from ESPN's public scoreboard).

Ratings model: time-weighted ridge regression on points scored (offence/defence per team + home advantage),
then a second-stage logistic model adding rest/back-to-back, recent form and head-to-head.
Evaluated walk-forward on games the model never saw. Historical betting lines are not available for free,
so spread/total lines (shown for same-day games) are NOT backtested against the bookmaker.
"""
from __future__ import annotations

import json
import sys
import time as _time
import warnings
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
from data import ROOT

DATA = ROOT / "data"
CACHE = DATA / "nba"
CACHE.mkdir(parents=True, exist_ok=True)
URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={}"
FIRST_SEASON = 2022          # 2022-23 -> 4 full seasons + current
HL, REG = 60.0, 30.0         # rating half-life (days) and ridge strength, tuned on 2024-25
WF_START = "2023-10-01"
TEST_START = pd.Timestamp("2025-10-01")
MIN_P = 0.60


# ------------------------------------------------------------------ download
def _am_to_dec(s) -> float | None:
    try:
        a = float(str(s).replace("+", ""))
    except (TypeError, ValueError):
        return None
    return round(1 + (a / 100 if a > 0 else 100 / abs(a)), 2)


def _parse(e: dict, day: str) -> dict | None:
    c = e["competitions"][0]
    comp = {t["homeAway"]: t for t in c["competitors"]}
    if "home" not in comp or "away" not in comp:
        return None
    o = (c.get("odds") or [{}])[0]
    ml = o.get("moneyline") or {}
    g = dict(
        id=e["id"], day=day, utc=e["date"], stype=e.get("season", {}).get("type", 2),
        done=bool(e["status"]["type"]["completed"]), state=e["status"]["type"]["name"],
        home=comp["home"]["team"]["displayName"], away=comp["away"]["team"]["displayName"],
        hp=comp["home"].get("score"), ap=comp["away"].get("score"),
        spread=o.get("spread"), total=o.get("overUnder"),
        ml_h=_am_to_dec(((ml.get("home") or {}).get("close") or {}).get("odds")),
        ml_a=_am_to_dec(((ml.get("away") or {}).get("close") or {}).get("odds")),
    )
    return g


def _fetch_day(d: date) -> None:
    path = CACHE / f"{d:%Y%m%d}.json"
    if path.exists() and d < date.today() - timedelta(days=3):
        return
    for attempt in range(3):
        try:
            r = requests.get(URL.format(f"{d:%Y%m%d}"), timeout=30)
            if r.status_code == 200:
                games = [g for g in (_parse(e, f"{d:%Y-%m-%d}") for e in r.json().get("events", [])) if g]
                path.write_text(json.dumps(games))
                return
        except (requests.RequestException, ValueError, KeyError):
            pass
        _time.sleep(1 + attempt)


def download_all() -> None:
    today = date.today()
    days = []
    for y in range(FIRST_SEASON, today.year + 1):
        d, end = date(y, 10, 1), min(date(y + 1, 6, 30), today + timedelta(days=3))
        while d <= end:
            days.append(d)
            d += timedelta(days=1)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(_fetch_day, days))


LINES_FILE = DATA / "nba_lines.json"      # {event id: {"total", "spread", "book"} or null}; committed to git
CORE = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events/{0}/competitions/{0}/odds"
_LINES: dict | None = None


def _lines() -> dict:
    global _LINES
    if _LINES is None:
        _LINES = json.loads(LINES_FILE.read_text()) if LINES_FILE.exists() else {}
    return _LINES


def fetch_line(eid, cache: bool = True) -> dict | None:
    """Closing over/under and home spread for one game from ESPN's core API (None if no line exists)."""
    eid = str(eid)
    if cache and eid in _lines():
        return _lines()[eid]
    for attempt in range(3):
        try:
            r = requests.get(CORE.format(eid), timeout=30)
            if r.status_code in (200, 404):
                line = None
                if r.status_code == 200:
                    items = [x for x in r.json().get("items", []) if "live" not in x.get("provider", {}).get("name", "").lower()]
                    if items and items[0].get("overUnder") and items[0].get("spread") is not None:
                        it = items[0]
                        line = dict(total=float(it["overUnder"]), spread=float(it["spread"]), book=it["provider"]["name"])
                if cache:
                    _lines()[eid] = line
                return line
        except (requests.RequestException, ValueError, KeyError):
            pass
        _time.sleep(1 + attempt)
    return None


def download_lines(ids, workers: int = 32) -> None:
    """Fetch lines for games we do not have yet, then save the whole table once."""
    todo = [str(i) for i in ids if str(i) not in _lines()]
    if todo:
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(fetch_line, todo))
        LINES_FILE.write_text(json.dumps(_lines(), separators=(",", ":")))


def attach_lines(fin: pd.DataFrame) -> pd.DataFrame:
    L = _lines()
    ln = [L.get(str(i)) for i in fin.id]
    fin = fin.copy()
    fin["line_total"] = [l["total"] if l else np.nan for l in ln]
    fin["line_spread"] = [l["spread"] if l else np.nan for l in ln]
    return fin


def load_all() -> pd.DataFrame:
    rows = []
    for p in sorted(CACHE.glob("*.json")):
        rows += json.loads(p.read_text())
    df = pd.DataFrame(rows)
    df["Date"] = pd.to_datetime(df["day"])
    nba_teams = set(df[df.stype == 2].home) | set(df[df.stype == 2].away)
    df = df[df.home.isin(nba_teams) & df.away.isin(nba_teams) & ~df.stype.isin([1, 4])]
    return df.drop_duplicates("id").sort_values(["Date", "utc"]).reset_index(drop=True)


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    fin = df[df.done & df.hp.notna() & df.ap.notna()].copy()
    fin["hp"], fin["ap"] = fin.hp.astype(float), fin.ap.astype(float)
    fin = fin[(fin.hp > 0) & (fin.ap > 0)]
    up = df[~df.done & (df.state == "STATUS_SCHEDULED")].copy()
    return fin.reset_index(drop=True), up.reset_index(drop=True)


# -------------------------------------------------------------------- ratings
class Ratings:
    def __init__(self, hl=HL, reg=REG):
        self.xi, self.reg = np.log(2) / hl, reg

    def fit(self, df: pd.DataFrame, cutoff: pd.Timestamp) -> "Ratings":
        d = df[df.Date < cutoff]
        teams = sorted(set(d.home) | set(d.away))
        self.idx = {t: i for i, t in enumerate(teams)}
        n, m = len(teams), len(d)
        h, a = d.home.map(self.idx).to_numpy(), d.away.map(self.idx).to_numpy()
        w = np.exp(-self.xi * (cutoff - d.Date).dt.days.to_numpy(float))
        X = np.zeros((2 * m, 2 * n + 2))
        r = np.arange(m)
        X[r, h] = 1; X[r, n + a] = -1; X[r, 2 * n] = 1; X[r, 2 * n + 1] = 1          # home points
        X[m + r, a] = 1; X[m + r, n + h] = -1; X[m + r, 2 * n] = 1                    # away points
        y = np.concatenate([d.hp.to_numpy(), d.ap.to_numpy()])
        W = np.concatenate([w, w])
        R = np.diag([self.reg] * (2 * n) + [0.0, 0.0]) * W.mean()
        beta = np.linalg.solve(X.T @ (X * W[:, None]) + R, X.T @ (W * y))
        self.n, self.off, self.dff = n, beta[:n], beta[n:2 * n]
        self.mu, self.ha = beta[2 * n], beta[2 * n + 1]
        return self

    def predict(self, home: str, away: str) -> tuple[float, float]:
        oh = self.off[self.idx[home]] if home in self.idx else 0.0
        dh = self.dff[self.idx[home]] if home in self.idx else 0.0
        oa = self.off[self.idx[away]] if away in self.idx else 0.0
        da = self.dff[self.idx[away]] if away in self.idx else 0.0
        return self.mu + self.ha + oh - da, self.mu + oa - dh


# ------------------------------------------------------------------- features
class State:
    def __init__(self):
        self.last: dict[str, pd.Timestamp] = {}
        self.form: dict[str, deque] = defaultdict(lambda: deque(maxlen=10))
        self.h2h: dict[frozenset, deque] = defaultdict(lambda: deque(maxlen=6))
        self.tot: dict[str, deque] = defaultdict(lambda: deque(maxlen=10))

    def feats(self, home: str, away: str, day: pd.Timestamp) -> dict:
        rest = lambda t: float(min((day - self.last[t]).days, 5)) if t in self.last else 3.0
        fm = lambda t: (sum(self.form[t]) / (len(self.form[t]) + 3)) if self.form[t] else 0.0  # shrunk avg margin
        rh, ra = rest(home), rest(away)
        meets = self.h2h[frozenset((home, away))]
        hm = sum(m if h == home else -m for h, m in meets) / (len(meets) + 3)
        rtot = lambda t: (sum(self.tot[t]) + 3 * 224.0) / (len(self.tot[t]) + 3)   # shrunk avg points in this team's games
        return dict(b2b_h=float(rh <= 1), b2b_a=float(ra <= 1), rest_diff=rh - ra, form_h=fm(home), form_a=fm(away),
                    h2h_margin=hm, h2h_n=float(len(meets)), rec_total=(rtot(home) + rtot(away)) / 2)

    def update(self, home, away, hp, ap, day):
        mg = hp - ap
        self.form[home].append(mg); self.form[away].append(-mg)
        self.h2h[frozenset((home, away))].append((home, mg))
        self.tot[home].append(hp + ap); self.tot[away].append(hp + ap)
        self.last[home] = self.last[away] = day


FEATS = ["pred_margin", "b2b_h", "b2b_a", "rest_diff", "form_h", "form_a", "h2h_margin", "h2h_n"]


def feature_table(fin: pd.DataFrame) -> tuple[pd.DataFrame, State]:
    st, rows = State(), []
    for r in fin.itertuples():
        rows.append(st.feats(r.home, r.away, r.Date))
        st.update(r.home, r.away, r.hp, r.ap, r.Date)
    return pd.DataFrame(rows, index=fin.index), st


# ------------------------------------------------------------------ backtest
def walk_forward(fin: pd.DataFrame, start: str, end=None, hl=HL, reg=REG, step=14) -> pd.DataFrame:
    out, cut = [], pd.Timestamp(start)
    end = pd.Timestamp(end) if end else fin.Date.max() + timedelta(days=1)
    while cut < end:
        nxt = cut + timedelta(days=step)
        blk = fin[(fin.Date >= cut) & (fin.Date < nxt)]
        if len(blk):
            rt = Ratings(hl, reg).fit(fin, cut)
            p = np.array([rt.predict(r.home, r.away) for r in blk.itertuples()])
            out.append(pd.DataFrame({"idx": blk.index, "lh": p[:, 0], "la": p[:, 1]}))
        cut = nxt
    wf = pd.concat(out).set_index("idx")
    wf["pred_margin"], wf["pred_total"] = wf.lh - wf.la, wf.lh + wf.la
    return wf


def build_dataset(fin: pd.DataFrame, hl=HL, reg=REG, start=WF_START) -> pd.DataFrame:
    wf = walk_forward(fin, start, hl=hl, reg=reg)
    ft, _ = feature_table(fin)
    bt = fin.join(wf, how="inner").join(ft)
    bt["margin"], bt["total"] = bt.hp - bt.ap, bt.hp + bt.ap
    bt["win"] = (bt.margin > 0).astype(int)
    return bt


class Stage2:
    def fit(self, bt: pd.DataFrame) -> "Stage2":
        self.clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000)).fit(bt[FEATS], bt.win)
        self.reg = make_pipeline(StandardScaler(), Ridge(alpha=50)).fit(bt[FEATS], bt.margin)
        self.sd_margin = float((bt.margin - self.reg.predict(bt[FEATS])).std())
        self.sd_total = float((bt.total - bt.pred_total).std())
        return self

    def predict(self, X: pd.DataFrame):
        return self.clf.predict_proba(X[FEATS])[:, 1], self.reg.predict(X[FEATS])


def tier(p): return "strong" if p >= 0.80 else ("solid" if p >= 0.70 else "lean")


ALT_GRID = np.arange(150.5, 300.5, 5.0)   # alternative total lines bookmakers commonly list (x0.5 and x5.5)
TOTAL_MIN_P = 0.65
TOTAL_SCALE = 1.06   # widen the error distribution 6%: scoring variance rose in 2025-26 and picks ran ~2 pts optimistic without it


class Totals:
    """Totals picks. The bookmaker's line is the centre: backtesting showed our own ratings add no skill over it
    (see the track record), so we do NOT shift the line. Probabilities come from the empirical distribution of
    (actual total - bookmaker line); our ratings only choose which side (over/under) to lean."""

    def fit(self, bt: pd.DataFrame) -> "Totals":
        d = bt.dropna(subset=["line_total"])
        self.resid = np.sort(((d.total - d.line_total) * TOTAL_SCALE).to_numpy())
        return self

    @staticmethod
    def lean(pred_total, line):
        return pred_total - line          # >= 0 -> ratings expect more points than the bookmaker

    def p_over(self, line: float, L: float) -> float:
        """P(total > L) given the bookmaker line."""
        return float(1 - np.searchsorted(self.resid, L - line, side="right") / len(self.resid))

    def pick(self, line: float, lean: float) -> dict | None:
        """Lean the way our ratings point, at the alternative line closest to the main line that is >= 65% likely."""
        side = "O" if lean >= 0 else "U"
        for L in sorted(ALT_GRID, key=lambda x: abs(x - line)):
            po = self.p_over(line, L)
            p = po if side == "O" else 1 - po
            if p >= TOTAL_MIN_P:
                return dict(market=f"{side}:{L:g}", label=f"{'Over' if side == 'O' else 'Under'} {L:g} total points",
                            p=round(p, 4), fair_odds=round(1 / p, 2), tier=tier(p), line=line, side=side, alt_line=float(L))
        return None


def evaluate_totals(bt: pd.DataFrame) -> dict:
    tr = bt[bt.Date < TEST_START]
    te = bt[(bt.Date >= TEST_START) & bt.line_total.notna()].copy()
    tm = Totals().fit(tr)
    te["lean"] = Totals.lean(te.pred_total, te.line_total)
    te["diff"] = te.total - te.line_total
    np_ = te[te["diff"] != 0]
    lean_hit = ((np_.lean >= 0) == (np_["diff"] > 0))
    rep = dict(test_from=str(TEST_START.date()), n=int(len(te)), n_train=int(tr.line_total.notna().sum()),
               mae_line=round(float(te["diff"].abs().mean()), 2),
               mae_ratings=round(float((te.total - te.pred_total).abs().mean()), 2),
               over_rate_at_line=round(float((np_["diff"] > 0).mean()), 3),
               lean_over_share=round(float((te.lean >= 0).mean()), 3),
               lean_acc_at_line=round(float(lean_hit.mean()), 3),
               roi_at_line_110=round(float(lean_hit.mean() * (100 / 110) - (1 - lean_hit.mean())), 3))
    rows = []
    for r in te.itertuples():
        pk = tm.pick(r.line_total, r.lean)
        if pk:
            L = pk["alt_line"]
            rows.append(dict(p=pk["p"], tier=pk["tier"], hit=int(r.total > L if pk["side"] == "O" else r.total < L)))
    d = pd.DataFrame(rows)
    rep["picks"] = dict(coverage=round(len(d) / len(te), 3), n=int(len(d)), hit_rate=round(float(d.hit.mean()), 3), avg_prob=round(float(d.p.mean()), 3))
    cal = d.groupby("tier").agg(n=("hit", "size"), predicted=("p", "mean"), actual=("hit", "mean"))
    rep["calibration"] = [dict(bucket=str(i), n=int(r.n), predicted=round(r.predicted, 3), actual=round(r.actual, 3)) for i, r in cal.iterrows()]
    return rep


def evaluate(bt: pd.DataFrame) -> dict:
    tr, te = bt[bt.Date < TEST_START], bt[bt.Date >= TEST_START].copy()
    s2 = Stage2().fit(tr)
    p, mg = s2.predict(te)
    te["p"], te["mg"] = p, mg
    y = te.win.to_numpy()
    ll = lambda q: float(-(y * np.log(np.clip(q, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - q, 1e-6, 1))).mean())
    p_rat = norm.cdf(te.pred_margin / s2.sd_margin).to_numpy() if hasattr(norm.cdf(te.pred_margin), "to_numpy") else norm.cdf(te.pred_margin / s2.sd_margin)
    home_rate = float(tr.win.mean())
    rep = dict(test_from=str(TEST_START.date()), n_test=len(te),
               home_always=dict(acc=round(float((y == 1).mean()), 4), logloss=ll(np.full(len(y), home_rate))),
               ratings_only=dict(acc=round(float(((p_rat > .5) == y).mean()), 4), logloss=round(ll(p_rat), 4)),
               final=dict(acc=round(float(((p > .5) == y).mean()), 4), logloss=round(ll(p), 4)),
               mae_margin=round(float((te.margin - te.mg).abs().mean()), 2),
               mae_total=round(float((te.total - te.pred_total).abs().mean()), 2),
               sd_margin=round(s2.sd_margin, 2), sd_total=round(s2.sd_total, 2))
    rep["home_always"]["logloss"] = round(rep["home_always"]["logloss"], 4)
    fav = np.where(p >= .5, p, 1 - p)
    hit = np.where(p >= .5, y == 1, y == 0).astype(int)
    d = pd.DataFrame({"p": fav, "hit": hit})
    d["tier"] = pd.cut(d.p, [0, .60, .70, .80, 1.01], labels=["none", "lean", "solid", "strong"], right=False)
    pk = d[d.p >= MIN_P]
    rep["picks"] = dict(coverage=round(float(len(pk) / len(d)), 3), n=int(len(pk)), hit_rate=round(float(pk.hit.mean()), 3),
                        avg_prob=round(float(pk.p.mean()), 3))
    cal = pk.groupby("tier", observed=True).agg(n=("hit", "size"), predicted=("p", "mean"), actual=("hit", "mean"))
    rep["calibration_top_pick"] = [dict(bucket=str(i), n=int(r.n), predicted=round(r.predicted, 3), actual=round(r.actual, 3))
                                   for i, r in cal.iterrows()]
    d["bin"] = pd.cut(d.p, [.5, .55, .60, .70, .80, 1.01], right=False)
    c1 = d.groupby("bin", observed=True).agg(n=("hit", "size"), predicted=("p", "mean"), actual=("hit", "mean"))
    rep["winner_by_confidence"] = [dict(bucket=str(i), n=int(r.n), predicted=round(r.predicted, 3), actual=round(r.actual, 3))
                                   for i, r in c1.iterrows()]
    return rep


# ------------------------------------------------------------------- predict
def form_str(fin: pd.DataFrame, team: str) -> str:
    m = fin[(fin.home == team) | (fin.away == team)].tail(5)
    return "".join("W" if ((r.hp > r.ap) == (r.home == team)) else "L" for r in m.itertuples())


def h2h_list(fin: pd.DataFrame, a: str, b: str) -> list[dict]:
    m = fin[((fin.home == a) & (fin.away == b)) | ((fin.home == b) & (fin.away == a))].tail(5)
    return [dict(date=r.day, home=r.home, away=r.away, score=f"{int(r.hp)}-{int(r.ap)}") for r in m.itertuples()][::-1]


def run(refresh_data=True) -> dict:
    if refresh_data:
        download_all()
    fin, up = split(load_all())
    download_lines(fin.id)                       # only games not already cached
    fin = attach_lines(fin)
    bt = build_dataset(fin)
    rep = evaluate(bt)
    rep["totals"] = evaluate_totals(bt)
    (DATA / "nba_backtest.json").write_text(json.dumps(rep, indent=2))
    s2 = Stage2().fit(bt)
    tm = Totals().fit(bt)
    rt = Ratings().fit(fin, fin.Date.max() + timedelta(days=1))
    _, st = feature_table(fin)
    today = pd.Timestamp(date.today())
    up = up[up.Date >= today - timedelta(days=1)]

    out = []
    for r in up.itertuples():
        lh, la = rt.predict(r.home, r.away)
        f = st.feats(r.home, r.away, r.Date)
        f["pred_margin"] = lh - la
        p, mg = s2.predict(pd.DataFrame([f]))
        ph, mg = float(p[0]), float(mg[0])
        ph = float(np.clip(ph, 0.02, 0.98))
        probs = {"H": ph, "A": 1 - ph}
        labels = {"H": f"{r.home} to win", "A": f"{r.away} to win"}
        fav = "H" if ph >= .5 else "A"
        pk = None
        if probs[fav] >= MIN_P:
            pk = dict(market=fav, label=labels[fav], p=round(probs[fav], 4), fair_odds=round(1 / probs[fav], 2), tier=tier(probs[fav]))
        groups = [dict(title="Result", markets=["H", "A"])]
        odds = {"H": r.ml_h, "A": r.ml_a}
        line = fetch_line(r.id, cache=False)                              # lines are often posted before the scoreboard shows them
        tl = line["total"] if line else (float(r.total) if r.total is not None and not pd.isna(r.total) else None)
        sp = line["spread"] if line else (float(r.spread) if r.spread is not None and not pd.isna(r.spread) else None)
        total_pick = total_info = None
        if tl is not None:
            lean = Totals.lean(lh + la, tl)
            po = tm.p_over(tl, tl)
            probs.update(OV=po, UN=1 - po)
            labels.update(OV=f"Over {tl:g}", UN=f"Under {tl:g}")
            groups.append(dict(title="Total points vs the bookmaker line", markets=["OV", "UN"]))
            total_pick = tm.pick(tl, lean)
            total_info = dict(line=tl, model_total=round(lh + la, 1), lean="Over" if lean >= 0 else "Under")
        if sp is not None:
            pc = float(norm.cdf((mg + sp) / s2.sd_margin))                # sp is the home handicap
            fmt = lambda x: f"{x:+g}"
            probs.update(SPH=pc, SPA=1 - pc)
            labels.update(SPH=f"{r.home} {fmt(sp)}", SPA=f"{r.away} {fmt(-sp)}")
            groups.append(dict(title="Handicap — experimental, not backtested", markets=["SPH", "SPA"]))
        kick = datetime.fromisoformat(r.utc.replace("Z", "+00:00")).astimezone(timezone.utc)
        out.append(dict(
            id=f"{r.id}", date=r.day, time=None, kickoff_utc=kick.isoformat(), div="NBA", league="NBA",
            home=r.home, away=r.away, exp=[round(lh, 1), round(la, 1)], likely_score=None,
            probs={k: round(v, 4) for k, v in probs.items()}, labels=labels, groups=groups,
            odds={k: float(v) for k, v in odds.items() if v is not None and not pd.isna(v)}, used_odds=False,
            pick=pk, alternatives=[], form_home=form_str(fin, r.home), form_away=form_str(fin, r.away),
            h2h=h2h_list(fin, r.home, r.away),
            data_quality="good" if (r.home in rt.idx and r.away in rt.idx) else "limited",
            exp_margin=round(mg, 1), total_pick=total_pick, total_info=total_info,
        ))
    import tracker
    results = {(r.day, r.home, r.away): (int(r.hp), int(r.ap)) for r in fin.itertuples()}
    out, live = tracker.update("basketball", out, results)
    res = dict(
        live_record=live,
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        data_through=f"{fin.Date.max():%Y-%m-%d}", n_matches_used=int(len(fin)),
        sport="basketball", exp_label="Expected points", main=["H", "A"],
        groups=[dict(title="Result", markets=["H", "A"])], leagues={"NBA": "NBA"}, labels={"H": "Home win", "A": "Away win"},
        fixtures=out, backtest=rep,
    )
    (DATA / "basketball.json").write_text(json.dumps(res, indent=1, default=float, allow_nan=False))
    return res


def tune() -> None:
    fin, _ = split(load_all())
    for hl in (30, 45, 60, 80):
        for reg in (20, 50, 100):
            wf = walk_forward(fin, "2024-10-01", "2025-07-01", hl=hl, reg=reg)
            d = fin.join(wf, how="inner")
            y = (d.hp > d.ap).astype(int)
            p = norm.cdf(d.pred_margin / 12.5)
            ll = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
            mae = ((d.hp - d.ap) - d.pred_margin).abs().mean()
            print(f"hl={hl:4d} reg={reg:3d}  n={len(d)} acc={((p > .5) == y).mean():.4f} logloss={ll:.4f} margin MAE={mae:.2f}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "tune":
        tune()
    elif len(sys.argv) > 1 and sys.argv[1] == "lines":
        fin, _ = split(load_all())
        download_lines(fin.id)
        fin = attach_lines(fin)
        print(f"{fin.line_total.notna().sum()} of {len(fin)} games have a closing total")
    elif len(sys.argv) > 1 and sys.argv[1] == "download":
        download_all()
        fin, up = split(load_all())
        print(f"{len(fin)} finished games {fin.Date.min().date()} -> {fin.Date.max().date()}; {len(up)} scheduled")
    else:
        res = run()
        print(json.dumps(res["backtest"], indent=1))
        print(len(res["fixtures"]), "upcoming games")
