"""Download and load free football data from football-data.co.uk.

Past seasons are cached on disk; the current season and the fixtures file are
refreshed every run.
"""
from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

BASE = "https://football-data.co.uk"
SEASONS = ["2122", "2223", "2324", "2425", "2526", "2627"]  # ~5 full seasons + current
CURRENT = SEASONS[-1]

LEAGUES = {
    "E0": "England Premier League", "E1": "England Championship",
    "E2": "England League One", "E3": "England League Two", "EC": "England Conference",
    "SC0": "Scotland Premiership", "SC1": "Scotland Championship",
    "SC2": "Scotland League One", "SC3": "Scotland League Two",
    "D1": "Germany Bundesliga", "D2": "Germany 2. Bundesliga",
    "I1": "Italy Serie A", "I2": "Italy Serie B",
    "SP1": "Spain La Liga", "SP2": "Spain Segunda",
    "F1": "France Ligue 1", "F2": "France Ligue 2",
    "N1": "Netherlands Eredivisie", "B1": "Belgium Pro League",
    "P1": "Portugal Primeira Liga", "T1": "Turkey Super Lig", "G1": "Greece Super League",
}

KEEP = ["Div", "Date", "Time", "HomeTeam", "AwayTeam", "FTHG", "FTAG",
        "AvgH", "AvgD", "AvgA", "Avg>2.5", "Avg<2.5"]


def _get(url: str) -> bytes | None:
    try:
        r = requests.get(url, timeout=30, allow_redirects=True)
    except requests.RequestException:
        return None
    if r.status_code != 200 or r.content[:15].lower().startswith(b"<!doctype") or b"<html" in r.content[:200].lower():
        return None
    return r.content


def _download(task: tuple[str, str]) -> None:
    season, div = task
    path = RAW / f"{season}_{div}.csv"
    if path.exists() and season != CURRENT:
        return
    content = _get(f"{BASE}/mmz4281/{season}/{div}.csv")
    if content:
        path.write_bytes(content)


def download_all() -> None:
    tasks = [(s, d) for s in SEASONS for d in LEAGUES]
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(_download, tasks))
    fx = _get(f"{BASE}/fixtures.csv")
    if fx:
        (RAW / "fixtures.csv").write_bytes(fx)


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(path.read_bytes()), encoding="latin-1", on_bad_lines="skip")
    df.columns = [c.replace("﻿", "").replace("ï»¿", "").strip() for c in df.columns]
    df = df.dropna(subset=["HomeTeam", "AwayTeam"])
    for c in KEEP:
        if c not in df.columns:
            df[c] = pd.NA
    # Older files lack the Avg* columns; fall back to Bet365 / Bb averages when present.
    for new, alts in {"AvgH": ["BbAvH", "B365H"], "AvgD": ["BbAvD", "B365D"], "AvgA": ["BbAvA", "B365A"],
                      "Avg>2.5": ["BbAv>2.5", "B365>2.5"], "Avg<2.5": ["BbAv<2.5", "B365<2.5"]}.items():
        if df[new].isna().all():
            for a in alts:
                if a in df.columns:
                    df[new] = df[a]
                    break
    df = df[KEEP].copy()
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce", format="mixed")
    df = df.dropna(subset=["Date"])
    return df


def load_results() -> pd.DataFrame:
    """All finished matches, sorted by date."""
    frames = []
    for s in SEASONS:
        for d in LEAGUES:
            p = RAW / f"{s}_{d}.csv"
            if p.exists():
                f = _read(p)
                f["Season"] = s
                frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["FTHG", "FTAG"])
    df["FTHG"] = df["FTHG"].astype(int)
    df["FTAG"] = df["FTAG"].astype(int)
    for c in ["AvgH", "AvgD", "AvgA", "Avg>2.5", "Avg<2.5"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.sort_values("Date").reset_index(drop=True)


def load_fixtures() -> pd.DataFrame:
    p = RAW / "fixtures.csv"
    if not p.exists():
        return pd.DataFrame(columns=KEEP)
    df = _read(p)
    for c in ["AvgH", "AvgD", "AvgA", "Avg>2.5", "Avg<2.5"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.sort_values(["Date", "Time"]).reset_index(drop=True)


if __name__ == "__main__":
    download_all()
    r = load_results()
    print(f"{len(r)} matches, {r['Date'].min().date()} -> {r['Date'].max().date()}, "
          f"{r['Div'].nunique()} leagues, {len(set(r.HomeTeam) | set(r.AwayTeam))} teams")
    print(r.groupby("Season").size().to_string())
    f = load_fixtures()
    print(f"{len(f)} upcoming fixtures, {f['Date'].min().date()} -> {f['Date'].max().date()}")
