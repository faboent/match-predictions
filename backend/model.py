"""Time-weighted Dixon-Coles goals model (global fit across all leagues).

Each team has an attack and a defence rating; each league has a baseline goal
rate and home advantage. Recent matches count more (exponential decay) and
ratings are ridge-shrunk toward average so teams with little data stay sane.
Promoted/relegated teams link the leagues onto one common scale.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

MAX_G = 10


class DixonColes:
    def __init__(self, half_life_days: float = 540, reg: float = 4.0):
        self.xi = np.log(2) / half_life_days
        self.reg = reg

    # ------------------------------------------------------------------ fit
    def fit(self, df: pd.DataFrame, cutoff: pd.Timestamp) -> "DixonColes":
        df = df[df["Date"] < cutoff]
        self.cutoff = cutoff
        teams = sorted(set(df.HomeTeam) | set(df.AwayTeam))
        divs = sorted(df.Div.unique())
        self.t_idx = {t: i for i, t in enumerate(teams)}
        self.d_idx = {d: i for i, d in enumerate(divs)}
        T, L = len(teams), len(divs)
        h = df.HomeTeam.map(self.t_idx).to_numpy()
        a = df.AwayTeam.map(self.t_idx).to_numpy()
        lg = df.Div.map(self.d_idx).to_numpy()
        gh = df.FTHG.to_numpy(float)
        ga = df.FTAG.to_numpy(float)
        age = (cutoff - df.Date).dt.days.to_numpy(float)
        w = np.exp(-self.xi * age)
        reg = self.reg

        def nll(theta):
            att, dff = theta[:T], theta[T:2 * T]
            mu, ha = theta[2 * T:2 * T + L], theta[2 * T + L:]
            lh = np.exp(mu[lg] + ha[lg] + att[h] - dff[a])
            la = np.exp(mu[lg] + att[a] - dff[h])
            ll = (w * (gh * np.log(lh) - lh + ga * np.log(la) - la)).sum()
            loss = -ll + reg * (att @ att + dff @ dff)
            rh, ra = w * (gh - lh), w * (ga - la)
            g_att = np.bincount(h, rh, T) + np.bincount(a, ra, T)
            g_dff = -np.bincount(a, rh, T) - np.bincount(h, ra, T)
            g_mu = np.bincount(lg, rh + ra, L)
            g_ha = np.bincount(lg, rh, L)
            grad = -np.concatenate([g_att, g_dff, g_mu, g_ha])
            grad[:T] += 2 * reg * att
            grad[T:2 * T] += 2 * reg * dff
            return loss, grad

        x0 = np.zeros(2 * T + 2 * L)
        x0[2 * T:2 * T + L] = 0.25
        x0[2 * T + L:] = 0.25
        res = minimize(nll, x0, jac=True, method="L-BFGS-B", options={"maxiter": 500})
        th = res.x
        self.att, self.dff = th[:T], th[T:2 * T]
        self.mu, self.ha = th[2 * T:2 * T + L], th[2 * T + L:]
        self.mu_avg, self.ha_avg = float(self.mu.mean()), float(self.ha.mean())

        # effective (decayed) match count per team, for data-quality flags
        eff = np.bincount(h, w, T) + np.bincount(a, w, T)
        self.eff_matches = eff

        # Dixon-Coles low-score correlation, 1-D grid search
        lh = np.exp(self.mu[lg] + self.ha[lg] + self.att[h] - self.dff[a])
        la = np.exp(self.mu[lg] + self.att[a] - self.dff[h])
        low = (gh <= 1) & (ga <= 1)
        best, self.rho = -1e18, 0.0
        for rho in np.linspace(-0.25, 0.1, 36):
            tau = self._tau(gh[low], ga[low], lh[low], la[low], rho)
            if (tau <= 0).any():
                continue
            s = (w[low] * np.log(tau)).sum()
            if s > best:
                best, self.rho = s, rho
        return self

    @staticmethod
    def _tau(x, y, lh, la, rho):
        t = np.ones_like(lh)
        t = np.where((x == 0) & (y == 0), 1 - lh * la * rho, t)
        t = np.where((x == 0) & (y == 1), 1 + lh * rho, t)
        t = np.where((x == 1) & (y == 0), 1 + la * rho, t)
        t = np.where((x == 1) & (y == 1), 1 - rho, t)
        return t

    # -------------------------------------------------------------- predict
    def known(self, team: str) -> bool:
        return team in self.t_idx

    def data_weight(self, team: str) -> float:
        return float(self.eff_matches[self.t_idx[team]]) if team in self.t_idx else 0.0

    def rates(self, home: str, away: str, div: str) -> tuple[float, float]:
        mu = self.mu[self.d_idx[div]] if div in self.d_idx else self.mu_avg
        ha = self.ha[self.d_idx[div]] if div in self.d_idx else self.ha_avg
        ah = self.att[self.t_idx[home]] if home in self.t_idx else 0.0
        dh = self.dff[self.t_idx[home]] if home in self.t_idx else 0.0
        aa = self.att[self.t_idx[away]] if away in self.t_idx else 0.0
        da = self.dff[self.t_idx[away]] if away in self.t_idx else 0.0
        return float(np.exp(mu + ha + ah - da)), float(np.exp(mu + aa - dh))

    def score_matrix(self, home: str, away: str, div: str) -> np.ndarray:
        lh, la = self.rates(home, away, div)
        g = np.arange(MAX_G + 1)
        m = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
        m[0, 0] *= 1 - lh * la * self.rho
        m[0, 1] *= 1 + lh * self.rho
        m[1, 0] *= 1 + la * self.rho
        m[1, 1] *= 1 - self.rho
        return m / m.sum()


def markets_from_matrix(m: np.ndarray) -> dict[str, float]:
    """Turn a score matrix into probabilities for every market we offer."""
    n = m.shape[0]
    i, j = np.indices((n, n))
    p = {
        "H": m[i > j].sum(), "D": m[i == j].sum(), "A": m[i < j].sum(),
        "O1.5": m[i + j >= 2].sum(), "O2.5": m[i + j >= 3].sum(), "O3.5": m[i + j >= 4].sum(),
        "BTTS": m[(i > 0) & (j > 0)].sum(),
    }
    p["1X"], p["X2"], p["12"] = p["H"] + p["D"], p["D"] + p["A"], p["H"] + p["A"]
    p["U1.5"], p["U2.5"], p["U3.5"] = 1 - p["O1.5"], 1 - p["O2.5"], 1 - p["O3.5"]
    p["NoBTTS"] = 1 - p["BTTS"]
    return {k: float(v) for k, v in p.items()}
