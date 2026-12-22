"""Curvas em maturidades fixas e fatores Nelson-Siegel."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

DIR = Path(__file__).parent / "dados"
MATS = np.array([3, 6, 9, 12, 15, 18, 21, 24, 30, 36, 48, 60, 72, 84, 96, 108])
# DI e juro real contam dias úteis (252); cupom cambial é linear em dias corridos (360)
BASE = {"PRE": ("du", 21), "DIC": ("du", 21), "DOC": ("dc", 30)}


def painel(curva, mats=MATS):
    """DataFrame data x maturidade (meses), taxas em % a.a. como a B3 divulga."""
    arq = DIR / f"painel_{curva}.parquet"
    brutos = sorted((DIR / "brutos").glob("*.parquet"))
    if arq.exists() and arq.stat().st_mtime > max(b.stat().st_mtime for b in brutos):
        return pd.read_parquet(arq).rename(columns=int)[list(mats)]
    col, passo = BASE[curva]
    d = pd.concat(pd.read_parquet(b, filters=[("curva", "==", curva)]) for b in brutos)
    linhas = {}
    for data, g in d.groupby("data"):
        g = g.drop_duplicates(col).sort_values(col)
        x, y = g[col].to_numpy(float), g.taxa.to_numpy()
        ok = x >= 10                      # a ponta de poucos dias é ruído p/ o spline
        if ok.sum() > 5 and x.max() >= MATS[-1] * passo:
            linhas[data] = CubicSpline(x[ok], y[ok])(MATS * passo)
    p = pd.DataFrame(linhas, index=MATS).T
    p.index = pd.to_datetime(p.index)
    p = p.sort_index().loc["2006-05-24":]      # início da tese; antes disso só o wp146.py usa
    if curva == "DIC":
        # A B3 publica picos de um dia no DI x IPCA (ex.: 31/05/2024, -539 bps em 12m, desfeito
        # no pregão seguinte). Filtro causal: só usa o passado, não antecipa informação.
        med = p.rolling(5, min_periods=1).median()
        p = p.where((p - med).abs() <= 0.60, med)
    p.rename(columns=str).to_parquet(arq)
    return p[list(mats)]


def cargas(lam, mats=MATS):
    x = lam * np.asarray(mats, float)
    s = (1 - np.exp(-x)) / x
    return np.column_stack([np.ones_like(x), s, s - np.exp(-x)])


def fatores(Y, lam, mats=MATS):
    return np.linalg.lstsq(cargas(lam, mats), np.asarray(Y).T, rcond=None)[0].T


def melhor_lambda(Y, mats=MATS):
    Y = np.asarray(Y)
    sse = lambda l: ((Y - fatores(Y, l, mats) @ cargas(l, mats).T) ** 2).sum()
    g = np.linspace(.01, 1, 100)
    i = int(np.argmin([sse(l) for l in g]))
    return minimize_scalar(sse, bounds=(g[max(i-1, 0)], g[min(i+1, 99)]), method="bounded").x
