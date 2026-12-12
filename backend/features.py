"""Head-to-head, recent form and rest-day features, computed strictly from past matches."""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
import pandas as pd

K = 2.0  # shrinkage strength toward league-average priors
PRIOR = dict(ppg=1.35, gf=1.4, ga=1.4, goals=2.75, btts=0.5)
H2H_MAX = 6
FORM_N = 5

FEATURE_COLS = [
    "ppg_h", "gf_h", "ga_h", "rest_h", "ppg_a", "gf_a", "ga_a", "rest_a",
    "h2h_n", "h2h_ppg", "h2h_gd", "h2h_goals", "h2h_btts",
]


class FeatureState:
    def __init__(self):
        self.form: dict[str, deque] = defaultdict(lambda: deque(maxlen=FORM_N))
        self.last_date: dict[str, pd.Timestamp] = {}
        self.h2h: dict[frozenset, deque] = defaultdict(lambda: deque(maxlen=H2H_MAX))

    def _form(self, team: str, date: pd.Timestamp) -> tuple[float, float, float, float]:
        f = self.form[team]
        n = len(f)
        pts = sum(x[0] for x in f)
        gf = sum(x[1] for x in f)
        ga = sum(x[2] for x in f)
        rest = (date - self.last_date[team]).days if team in self.last_date else 7
        return ((pts + K * PRIOR["ppg"]) / (n + K), (gf + K * PRIOR["gf"]) / (n + K),
                (ga + K * PRIOR["ga"]) / (n + K), float(min(max(rest, 1), 14)))

    def features(self, home: str, away: str, date: pd.Timestamp) -> dict[str, float]:
        ppg_h, gf_h, ga_h, rest_h = self._form(home, date)
        ppg_a, gf_a, ga_a, rest_a = self._form(away, date)
        meets = self.h2h[frozenset((home, away))]
        n = len(meets)
        pts = gd = tot = btts = 0.0
        for mh, hg, ag in meets:  # (home team of that meeting, its goals, away goals)
            g_for, g_ag = (hg, ag) if mh == home else (ag, hg)
            pts += 3 if g_for > g_ag else (1 if g_for == g_ag else 0)
            gd += g_for - g_ag
            tot += hg + ag
            btts += 1 if hg > 0 and ag > 0 else 0
        return dict(
            ppg_h=ppg_h, gf_h=gf_h, ga_h=ga_h, rest_h=rest_h,
            ppg_a=ppg_a, gf_a=gf_a, ga_a=ga_a, rest_a=rest_a,
            h2h_n=float(n),
            h2h_ppg=(pts + K * PRIOR["ppg"]) / (n + K),
            h2h_gd=gd / (n + K),
            h2h_goals=(tot + K * PRIOR["goals"]) / (n + K),
            h2h_btts=(btts + K * PRIOR["btts"]) / (n + K),
        )

    def update(self, home: str, away: str, hg: int, ag: int, date: pd.Timestamp) -> None:
        self.form[home].append((3 if hg > ag else (1 if hg == ag else 0), hg, ag))
        self.form[away].append((3 if ag > hg else (1 if hg == ag else 0), ag, hg))
        self.last_date[home] = self.last_date[away] = date
        self.h2h[frozenset((home, away))].append((home, hg, ag))


def build_feature_table(df: pd.DataFrame) -> tuple[pd.DataFrame, FeatureState]:
    """Features for every historical match (as known before kickoff) plus the end state."""
    st = FeatureState()
    rows = []
    for r in df.itertuples():
        d = st.features(r.HomeTeam, r.AwayTeam, r.Date)
        d.update(Date=r.Date, Home=r.HomeTeam, Away=r.AwayTeam)
        rows.append(d)
        st.update(r.HomeTeam, r.AwayTeam, r.FTHG, r.FTAG, r.Date)
    return pd.DataFrame(rows), st
