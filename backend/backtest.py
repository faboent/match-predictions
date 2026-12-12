"""Walk-forward backtest: refit every STEP days using only past data, predict the next block."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from data import load_results
from model import DixonColes, markets_from_matrix

STEP = 28


def walk_forward(df: pd.DataFrame, start: str, end: str, half_life=540, reg=4.0, step=STEP) -> pd.DataFrame:
    rows = []
    cut = pd.Timestamp(start)
    end = pd.Timestamp(end)
    while cut < end:
        nxt = cut + pd.Timedelta(days=step)
        block = df[(df.Date >= cut) & (df.Date < nxt)]
        if len(block):
            m = DixonColes(half_life, reg).fit(df, cut)
            for r in block.itertuples():
                p = markets_from_matrix(m.score_matrix(r.HomeTeam, r.AwayTeam, r.Div))
                p.update(Date=r.Date, Div=r.Div, Home=r.HomeTeam, Away=r.AwayTeam,
                         FTHG=r.FTHG, FTAG=r.FTAG,
                         known=m.known(r.HomeTeam) and m.known(r.AwayTeam),
                         dw_h=m.data_weight(r.HomeTeam), dw_a=m.data_weight(r.AwayTeam))
                rows.append(p)
        cut = nxt
    return pd.DataFrame(rows)


def add_market_probs(bt: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Attach margin-removed bookmaker probabilities (1X2 and O/U 2.5)."""
    key = ["Date", "HomeTeam", "AwayTeam"]
    r = raw[key + ["AvgH", "AvgD", "AvgA", "Avg>2.5", "Avg<2.5"]].rename(
        columns={"HomeTeam": "Home", "AwayTeam": "Away"})
    bt = bt.merge(r.drop_duplicates(["Date", "Home", "Away"]), on=["Date", "Home", "Away"], how="left")
    inv = 1 / bt[["AvgH", "AvgD", "AvgA"]]
    s = inv.sum(axis=1)
    bt["mH"], bt["mD"], bt["mA"] = inv["AvgH"] / s, inv["AvgD"] / s, inv["AvgA"] / s
    inv2 = 1 / bt[["Avg>2.5", "Avg<2.5"]]
    s2 = inv2.sum(axis=1)
    bt["mO2.5"], bt["mU2.5"] = inv2["Avg>2.5"] / s2, inv2["Avg<2.5"] / s2
    return bt


def outcome(bt: pd.DataFrame) -> pd.DataFrame:
    bt = bt.copy()
    bt["res"] = np.select([bt.FTHG > bt.FTAG, bt.FTHG == bt.FTAG], [0, 1], 2)  # 0=H 1=D 2=A
    bt["over25"] = (bt.FTHG + bt.FTAG >= 3).astype(int)
    bt["btts"] = ((bt.FTHG > 0) & (bt.FTAG > 0)).astype(int)
    return bt


def score_1x2(bt: pd.DataFrame, cols=("H", "D", "A")) -> dict:
    P = bt[list(cols)].to_numpy()
    y = bt.res.to_numpy()
    ll = -np.log(np.clip(P[np.arange(len(y)), y], 1e-9, 1)).mean()
    brier = ((P - np.eye(3)[y]) ** 2).sum(axis=1).mean()
    return dict(n=len(y), acc=(P.argmax(1) == y).mean(), logloss=ll, brier=brier)


def score_bin(p: np.ndarray, y: np.ndarray) -> dict:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return dict(n=len(y), acc=((p > .5) == y).mean(), logloss=-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def report(bt: pd.DataFrame, label: str) -> None:
    both = bt.dropna(subset=["mH"])
    print(f"\n=== {label}: {len(bt)} matches ({len(both)} with odds) ===")
    print("1X2 model :", {k: round(v, 4) for k, v in score_1x2(both).items()})
    print("1X2 market:", {k: round(v, 4) for k, v in score_1x2(both, ("mH", "mD", "mA")).items()})
    o = bt.dropna(subset=["mO2.5"])
    print("O2.5 model :", {k: round(v, 4) for k, v in score_bin(o["O2.5"].to_numpy(), o.over25.to_numpy()).items()})
    print("O2.5 market:", {k: round(v, 4) for k, v in score_bin(o["mO2.5"].to_numpy(), o.over25.to_numpy()).items()})
    print("BTTS model :", {k: round(v, 4) for k, v in score_bin(bt["BTTS"].to_numpy(), bt.btts.to_numpy()).items()})


if __name__ == "__main__":
    raw = load_results()
    hl, reg = float(sys.argv[1]) if len(sys.argv) > 1 else 540, float(sys.argv[2]) if len(sys.argv) > 2 else 4.0
    bt = walk_forward(raw, "2024-08-01", "2025-06-30", hl, reg)  # tuning season
    bt = outcome(add_market_probs(bt, raw))
    report(bt, f"VALIDATION 24/25 hl={hl} reg={reg}")
