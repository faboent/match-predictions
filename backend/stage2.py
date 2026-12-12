"""Second-stage models: blend goals-model probabilities with form, h2h and (when available) bookmaker odds.

Trained only on out-of-sample walk-forward predictions, so the evaluation numbers are honest.
"""
from __future__ import annotations

import json
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backtest import add_market_probs, outcome, score_1x2, score_bin, walk_forward
from data import ROOT, load_results
from features import FEATURE_COLS, build_feature_table

DATA = ROOT / "data"
HL, REG = 540, 2.5
WF_START = "2023-08-01"
TEST_START = pd.Timestamp("2025-08-01")
MIN_P, MIN_LIFT = 0.60, 0.05

MARKETS = ["H", "D", "A", "1X", "X2", "12", "O1.5", "U1.5", "O2.5", "U2.5", "O3.5", "U3.5", "BTTS", "NoBTTS"]
BIN = {"O1.5": "over15", "O2.5": "over25", "O3.5": "over35", "BTTS": "btts"}
GOAL_FEATS = ["gf_h", "ga_h", "gf_a", "ga_a", "h2h_goals", "h2h_btts"]


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def design(df: pd.DataFrame, with_odds: bool) -> dict[str, np.ndarray]:
    X = {}
    eps = 1e-4
    base = np.column_stack([np.log(np.clip(df.H, eps, 1) / np.clip(df.D, eps, 1)),
                            np.log(np.clip(df.A, eps, 1) / np.clip(df.D, eps, 1)),
                            df[FEATURE_COLS].to_numpy(float)])
    if with_odds:
        base = np.column_stack([base, np.log(df.mH / df.mD), np.log(df.mA / df.mD)])
    X["1x2"] = base
    for m in BIN:
        cols = [logit(df[m]), df[GOAL_FEATS].to_numpy(float)]
        if with_odds and m == "O2.5":
            cols.append(logit(df["mO2.5"]))
        X[m] = np.column_stack(cols)
    return X


def pipe(C=0.5):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))


class Stage2:
    def fit(self, df: pd.DataFrame) -> "Stage2":
        self.models = {}
        for with_odds in (False, True):
            d = df.dropna(subset=["mH", "mO2.5"]) if with_odds else df
            X = design(d, with_odds)
            self.models[(with_odds, "1x2")] = pipe().fit(X["1x2"], d.res)
            for m, ycol in BIN.items():
                self.models[(with_odds, m)] = pipe().fit(X[m], d[ycol])
        return self

    def _predict(self, df: pd.DataFrame, with_odds: bool) -> pd.DataFrame:
        X = design(df, with_odds)
        P = self.models[(with_odds, "1x2")].predict_proba(X["1x2"])
        out = pd.DataFrame({"H": P[:, 0], "D": P[:, 1], "A": P[:, 2]}, index=df.index)
        for m in BIN:
            out[m] = self.models[(with_odds, m)].predict_proba(X[m])[:, 1]
        return self._derive(out)

    @staticmethod
    def _derive(o: pd.DataFrame) -> pd.DataFrame:
        o["1X"], o["X2"], o["12"] = o.H + o.D, o.D + o.A, o.H + o.A
        o["U1.5"], o["U2.5"], o["U3.5"], o["NoBTTS"] = 1 - o["O1.5"], 1 - o["O2.5"], 1 - o["O3.5"], 1 - o["BTTS"]
        return o[MARKETS]

    def predict(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Returns (final probs, model-only probs). Final uses bookmaker odds where present."""
        pm = self._predict(df, False)
        final = pm.copy()
        has = df.mH.notna() & df["mO2.5"].notna()
        if has.any():
            final.loc[has] = self._predict(df[has], True)
        return final, pm


def targets(bt: pd.DataFrame) -> pd.DataFrame:
    bt = outcome(bt)
    bt["over15"] = (bt.FTHG + bt.FTAG >= 2).astype(int)
    bt["over35"] = (bt.FTHG + bt.FTAG >= 4).astype(int)
    return bt


def hit(bt: pd.DataFrame, market: str) -> np.ndarray:
    g = bt.FTHG + bt.FTAG
    return {
        "H": bt.res == 0, "D": bt.res == 1, "A": bt.res == 2,
        "1X": bt.res != 2, "X2": bt.res != 0, "12": bt.res != 1,
        "O1.5": g >= 2, "U1.5": g < 2, "O2.5": g >= 3, "U2.5": g < 3, "O3.5": g >= 4, "U3.5": g < 4,
        "BTTS": bt.btts == 1, "NoBTTS": bt.btts == 0,
    }[market].to_numpy().astype(int)


def build_dataset(refresh=False) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = load_results()
    cache = DATA / "wf.pkl"
    if cache.exists() and not refresh:
        wf = pd.read_pickle(cache)
    else:
        wf = walk_forward(raw, WF_START, str(raw.Date.max() + pd.Timedelta(days=1)), HL, REG)
        wf.to_pickle(cache)
    feats, _ = build_feature_table(raw)
    bt = wf.merge(feats, on=["Date", "Home", "Away"], how="left")
    bt = targets(add_market_probs(bt, raw))
    return bt, raw


def evaluate(bt: pd.DataFrame) -> dict:
    train, test = bt[bt.Date < TEST_START], bt[bt.Date >= TEST_START]
    s2 = Stage2().fit(train)
    final, pm = s2.predict(test)
    t = test.copy()
    for c in MARKETS:
        t[f"f_{c}"], t[f"m_{c}"] = final[c], pm[c]
    both = t.dropna(subset=["mH", "mO2.5"])
    rep: dict = {"test_from": str(TEST_START.date()), "n_test": len(t), "n_test_with_odds": len(both)}

    def one(label, cols):
        r = score_1x2(both, cols)
        rep[label] = {k: round(float(v), 4) for k, v in r.items()}
        print(f"{label:34s}", rep[label])

    one("1X2 bookmaker (odds, margin removed)", ("mH", "mD", "mA"))
    one("1X2 goals model only", ("H", "D", "A"))
    one("1X2 + form + h2h (no odds)", ("m_H", "m_D", "m_A"))
    one("1X2 + form + h2h + odds", ("f_H", "f_D", "f_A"))
    for label, col, y in [("O2.5 bookmaker", "mO2.5", both.over25), ("O2.5 goals model only", "O2.5", both.over25),
                          ("O2.5 + form + h2h (no odds)", "m_O2.5", both.over25),
                          ("O2.5 + form + h2h + odds", "f_O2.5", both.over25),
                          ("BTTS goals model only", "BTTS", both.btts), ("BTTS + form + h2h", "m_BTTS", both.btts)]:
        rep[label] = {k: round(float(v), 4) for k, v in score_bin(both[col].to_numpy(), y.to_numpy()).items()}
        print(f"{label:34s}", rep[label])

    # ---- the actual pick rule used on the site: highest "lift over base rate" among markets with p >= MIN_P ----
    base = pd.Series({m: hit(train, m).mean() for m in MARKETS})
    P = t[[f"f_{c}" for c in MARKETS]].rename(columns=lambda c: c[2:])
    lift = P.sub(base)
    sc = lift.where((P >= MIN_P) & (lift >= MIN_LIFT)).fillna(-9).to_numpy()
    ok = sc.max(1) > -9
    names = np.array(MARKETS)[sc.argmax(1)]
    picks = pd.DataFrame({"market": names[ok],
                          "p": P.to_numpy()[np.arange(len(P)), sc.argmax(1)][ok],
                          "hit": [hit(t.iloc[[i]], names[i])[0] for i in np.where(ok)[0]]})
    picks["tier"] = pd.cut(picks.p, [0, .70, .80, 1.0], labels=["lean", "solid", "strong"], right=False)
    rep["picks"] = dict(coverage=round(float(ok.mean()), 3), n=int(ok.sum()), hit_rate=round(float(picks.hit.mean()), 3),
                        avg_prob=round(float(picks.p.mean()), 3))
    cal = picks.groupby("tier", observed=True).agg(n=("hit", "size"), predicted=("p", "mean"), actual=("hit", "mean"))
    rep["calibration_top_pick"] = [dict(bucket=str(i), n=int(r.n), predicted=round(r.predicted, 3), actual=round(r.actual, 3))
                                   for i, r in cal.iterrows()]
    print("\nPICK RULE:", rep["picks"], "\nBy tier:\n", cal.round(3).to_string())
    best = picks

    fm = both[["f_H", "f_D", "f_A"]].to_numpy()
    conf1 = pd.DataFrame({"p": fm.max(1), "hit": (fm.argmax(1) == both.res.to_numpy()).astype(int)})
    conf1["bin"] = pd.cut(conf1.p, [0, .45, .50, .55, .60, .70, 1.0])
    c1 = conf1.groupby("bin", observed=True).agg(n=("hit", "size"), predicted=("p", "mean"), actual=("hit", "mean"))
    rep["1x2_by_confidence"] = [dict(bucket=str(i), n=int(r.n), predicted=round(r.predicted, 3), actual=round(r.actual, 3))
                                for i, r in c1.iterrows()]
    print("\n1X2 winner pick accuracy by confidence:\n", c1.round(3).to_string())

    # ---- value test: model-only edge vs bookmaker, flat 1u stakes at average odds ----
    v = []
    for c, mc, oc in [("H", "mH", "AvgH"), ("D", "mD", "AvgD"), ("A", "mA", "AvgA")]:
        for edge in (0.03, 0.06, 0.10):
            sel = both[(both[f"m_{c}"] - both[mc]) >= edge]
            if len(sel):
                win = hit(sel, c)
                roi = float((win * sel[oc] - 1).mean())
                v.append(dict(market=c, min_edge=edge, bets=len(sel), hit=round(float(win.mean()), 3), roi=round(roi, 3)))
    rep["value_roi"] = v
    print("\nValue bets (model-only vs bookmaker), flat stake:")
    for r in v:
        print(" ", r)
    return rep


if __name__ == "__main__":
    bt, raw = build_dataset()
    print(f"walk-forward matches: {len(bt)}  ({bt.Date.min().date()} -> {bt.Date.max().date()})\n")
    rep = evaluate(bt)
    (DATA / "backtest_report.json").write_text(json.dumps(rep, indent=2, default=float))
    print("\nsaved backtest_report.json")
