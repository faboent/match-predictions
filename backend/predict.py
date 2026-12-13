"""Daily football pipeline: refresh data -> refit -> predict every upcoming fixture -> write predictions.json."""
from __future__ import annotations

import contextlib
import io
import json
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

from data import LEAGUES, ROOT, download_all, load_fixtures, load_results
from features import FEATURE_COLS, build_feature_table
from model import DixonColes, markets_from_matrix
from stage2 import HL, MARKETS, MIN_LIFT, MIN_P, REG, Stage2, build_dataset, evaluate, hit

OUT = ROOT / "data" / "predictions.json"
LABELS = {
    "H": "Home win", "D": "Draw", "A": "Away win", "1X": "Home or draw", "X2": "Draw or away",
    "12": "Home or away (no draw)", "O1.5": "Over 1.5 goals", "U1.5": "Under 1.5 goals",
    "O2.5": "Over 2.5 goals", "U2.5": "Under 2.5 goals", "O3.5": "Over 3.5 goals",
    "U3.5": "Under 3.5 goals", "BTTS": "Both teams to score", "NoBTTS": "Not both teams to score",
}
LIMITED_DATA = 10.0           # decayed match count below which a team's rating is shaky


def tier(p: float) -> str:
    return "strong" if p >= 0.80 else ("solid" if p >= 0.70 else "lean")


def form_string(raw: pd.DataFrame, team: str, n=5) -> str:
    m = raw[(raw.HomeTeam == team) | (raw.AwayTeam == team)].tail(n)
    out = []
    for r in m.itertuples():
        gf, ga = (r.FTHG, r.FTAG) if r.HomeTeam == team else (r.FTAG, r.FTHG)
        out.append("W" if gf > ga else ("D" if gf == ga else "L"))
    return "".join(out)


def h2h_list(raw: pd.DataFrame, a: str, b: str, n=5) -> list[dict]:
    m = raw[((raw.HomeTeam == a) & (raw.AwayTeam == b)) | ((raw.HomeTeam == b) & (raw.AwayTeam == a))].tail(n)
    return [dict(date=r.Date.strftime("%Y-%m-%d"), home=r.HomeTeam, away=r.AwayTeam, score=f"{r.FTHG}-{r.FTAG}")
            for r in m.itertuples()][::-1]


def run(refresh_data=True) -> dict:
    if refresh_data:
        download_all()
    bt, raw = build_dataset(refresh=True)
    fx = load_fixtures()
    fx = fx[fx.Div.isin(LEAGUES)].reset_index(drop=True)

    report_path = ROOT / "data" / "backtest_report.json"
    with contextlib.redirect_stdout(io.StringIO()):
        report_path.write_text(json.dumps(evaluate(bt), indent=2, default=float))
    s2 = Stage2().fit(bt)
    dc = DixonColes(HL, REG).fit(raw, raw.Date.max() + pd.Timedelta(days=1))
    _, state = build_feature_table(raw)

    rows = []
    for r in fx.itertuples():
        m = dc.score_matrix(r.HomeTeam, r.AwayTeam, r.Div)
        row = markets_from_matrix(m)
        row.update(state.features(r.HomeTeam, r.AwayTeam, r.Date))
        rows.append(row)
    X = pd.DataFrame(rows)
    X["AvgH"], X["AvgD"], X["AvgA"] = fx.AvgH, fx.AvgD, fx.AvgA
    X["Avg>2.5"], X["Avg<2.5"] = fx["Avg>2.5"], fx["Avg<2.5"]
    inv = 1 / X[["AvgH", "AvgD", "AvgA"]]
    X["mH"], X["mD"], X["mA"] = [inv[c] / inv.sum(axis=1) for c in ["AvgH", "AvgD", "AvgA"]]
    inv2 = 1 / X[["Avg>2.5", "Avg<2.5"]]
    X["mO2.5"] = inv2["Avg>2.5"] / inv2.sum(axis=1)
    final, _ = s2.predict(X)

    train = bt
    base = pd.Series({m: hit(train, m).mean() for m in MARKETS})
    lift = final.sub(base)

    out = []
    for i, r in enumerate(fx.itertuples()):
        p = final.iloc[i]
        cand = [(m, p[m], lift.iloc[i][m]) for m in MARKETS if p[m] >= MIN_P and lift.iloc[i][m] >= MIN_LIFT]
        cand.sort(key=lambda c: -c[2])
        top = [dict(market=m, label=LABELS[m], p=round(float(pp), 4), fair_odds=round(1 / float(pp), 2), tier=tier(pp))
               for m, pp, _ in cand[:3]]
        lh, la = dc.rates(r.HomeTeam, r.AwayTeam, r.Div)
        sm = dc.score_matrix(r.HomeTeam, r.AwayTeam, r.Div)
        hi, ai = np.unravel_index(sm.argmax(), sm.shape)
        known = dc.known(r.HomeTeam) and dc.known(r.AwayTeam)
        weak = (not known) or min(dc.data_weight(r.HomeTeam), dc.data_weight(r.AwayTeam)) < LIMITED_DATA
        odds = {k: (None if pd.isna(v) else round(float(v), 2)) for k, v in
                dict(H=r.AvgH, D=r.AvgD, A=r.AvgA, **{"O2.5": getattr(fx.iloc[i], "Avg>2.5"), "U2.5": getattr(fx.iloc[i], "Avg<2.5")}).items()}
        out.append(dict(
            id=f"{r.Date:%Y%m%d}-{r.Div}-{i}", date=f"{r.Date:%Y-%m-%d}",
            time=None if pd.isna(r.Time) else str(r.Time), div=r.Div, league=LEAGUES[r.Div],
            home=r.HomeTeam, away=r.AwayTeam,
            exp=[round(lh, 2), round(la, 2)], likely_score=f"{hi}-{ai}",
            probs={m: round(float(p[m]), 4) for m in MARKETS},
            odds=odds, used_odds=bool(not pd.isna(X.mH.iloc[i]) and not pd.isna(X["mO2.5"].iloc[i])),
            pick=top[0] if top else None, alternatives=top[1:],
            form_home=form_string(raw, r.HomeTeam), form_away=form_string(raw, r.AwayTeam),
            h2h=h2h_list(raw, r.HomeTeam, r.AwayTeam),
            data_quality="limited" if weak else "good",
        ))

    import tracker
    results = {(f"{r.Date:%Y-%m-%d}", r.HomeTeam, r.AwayTeam): (r.FTHG, r.FTAG) for r in raw.itertuples()}
    # football-data.co.uk lags by days; fetch quick full-time scores (grading only, never used for training)
    try:
        import live_results
        quick = live_results.fetch(tracker.open_matches("football"))
        print(f"quick results for {len(quick)} open picks")
        for k, v in quick.items():
            results.setdefault(k, v)
    except Exception as exc:  # grading must never break the prediction run
        print("quick results unavailable:", exc)
    out, live = tracker.update("football", out, results)
    result = dict(
        live_record=live,
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        data_through=f"{raw.Date.max():%Y-%m-%d}", n_matches_used=int(len(raw)),
        sport="football", exp_label="Expected goals", main=["H", "D", "A"],
        groups=[dict(title="Result", markets=["H", "D", "A"]),
                dict(title="Double chance", markets=["1X", "X2", "12"]),
                dict(title="Goals", markets=["O1.5", "U1.5", "O2.5", "U2.5", "O3.5", "U3.5"]),
                dict(title="Both teams to score", markets=["BTTS", "NoBTTS"])],
        leagues=LEAGUES, labels=LABELS,
        fixtures=out,
        backtest=json.loads(report_path.read_text()) if report_path.exists() else None,
    )
    OUT.write_text(json.dumps(result, indent=1, default=float))
    return result


if __name__ == "__main__":
    res = run()
    f = res["fixtures"]
    picks = [x for x in f if x["pick"]]
    print(f"{len(f)} fixtures, {len(picks)} with a pick -> {OUT}")
    for x in f[:6]:
        print(x["date"], x["league"], "|", x["home"], "v", x["away"], "|", x["pick"] and (x["pick"]["label"], x["pick"]["p"], x["pick"]["tier"]), x["data_quality"])
