"""Mesmo teste de comparativo.py, agora com modelos que usam o Focus.

Focus               taxa de hoje + mudança da taxa curta média esperada pelo Focus (prêmio constante)
Focus + prêmio méd. média esperada pelo Focus + prêmio de prazo histórico (até a origem)
Média Forward+Focus média simples
Regressão Fwd+Focus pesos estimados só com o passado
Ridge+Focus         Ridge de comparativo.py com variáveis do Focus
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from comparativo import HS, INICIO, MATS_DE, carac, forward
from curvas import painel, cargas, fatores, melhor_lambda
from focus import trajetorias

D = Path(__file__).parent / "dados"


def esperado(c, S, I, C):
    """Trajetória esperada da taxa curta própria de cada curva."""
    return {"PRE": S, "DIC": S - I, "DOC": S - C}[c]


def media(X, ini, mats):
    A = np.concatenate([np.zeros((len(X), 1)), X.cumsum(1)], 1)
    fim = np.minimum(ini + mats, X.shape[1])
    return (A[:, fim] - A[:, [ini]]) / (fim - ini)


def previsoes(c, ts=None):
    mats = MATS_DE[c]
    Yd = painel(c, mats); Y = Yd.to_numpy()
    S, I, C = trajetorias(Yd.index)
    X = esperado(c, S, I, C)
    lam = melhor_lambda(Yd.loc[:INICIO], mats)
    L, F = cargas(lam, mats), fatores(Yd, lam, mats)
    foco = np.column_stack([S[:, 12] - S[:, 0], S[:, 24] - S[:, 0], I[:, 12], C[:, :12].mean(1)])
    rev = np.vstack([np.full((21, 4), np.nan), foco[21:] - foco[:-21]])
    Z = np.hstack([carac(F), foco, rev])
    if ts is None:
        t0 = Yd.index.searchsorted(pd.Timestamp(INICIO))
        ts = sorted({*range(t0, len(Y) - min(HS), 21), len(Y) - 1})
    hoje, linhas = media(X, 0, mats), []
    for h, hm in HS.items():
        futuro = media(X, hm, mats)
        dfo = futuro - hoje
        dfw = np.array([forward(y, mats, hm, c) for y in Y]) - Y
        for t in ts:
            p = {"Focus": Y[t] + dfo[t], "Média Forward+Focus": Y[t] + (dfo[t] + dfw[t]) / 2,
                 "Focus + prêmio méd.": futuro[t] + (Y[:t + 1] - hoje[:t + 1]).mean(0)}
            dy = Y[h:t + 1] - Y[:t + 1 - h]
            r = np.full(len(mats), np.nan)
            for j in np.flatnonzero(np.isfinite(dfw[t])):
                A = np.column_stack([dfw[:t + 1 - h, j], dfo[:t + 1 - h, j]])
                r[j] = Y[t, j] + np.linalg.lstsq(A, dy[:, j], rcond=None)[0] @ [dfw[t, j], dfo[t, j]]
            p["Regressão Fwd+Focus"] = r
            m = make_pipeline(StandardScaler(), Ridge(1000)).fit(Z[126:t + 1 - h], F[126 + h:t + 1] - F[126:t + 1 - h])
            p["Ridge+Focus"] = Y[t] + L @ m.predict(Z[[t]])[0]
            real = Y[t + h] if t + h < len(Y) else np.full(len(mats), np.nan)
            linhas += [(c, h, n, Yd.index[t], k, a, b) for n, v in p.items() for k, a, b in zip(mats, v, real)]
    d = pd.DataFrame(linhas, columns="curva h modelo origem mat prev real".split())
    return d


def salvar(c):
    d = previsoes(c)
    d.to_parquet(D / f"prev_focus_{c}.parquet")
    return c, d.origem.nunique()


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex:
        for r in ex.map(salvar, MATS_DE): print(r, flush=True)
