"""Corrida honesta de modelos para PRE (DI), DOC (cupom cambial) e DIC (juro real).

Origens mensais de 2012 em diante, janela expansiva, só dados disponíveis na origem.
Horizontes em dias úteis: 21, 126, 252 (1, 6 e 12 meses).
    python comparativo.py            # as três curvas
    python comparativo.py PRE        # só uma
"""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from curvas import MATS, painel, cargas, fatores, melhor_lambda
from reproduzir import HP, P, lags

HS = {21: 1, 126: 6, 252: 12}
INICIO = "2012-01-01"
# juro real curto é dominado por inflação corrente e pouca liquidez: usa >= 12 meses
MATS_DE = {"PRE": MATS, "DOC": MATS, "DIC": MATS[MATS >= 12]}


def forward(y, mats, hm, curva):
    """Curva que o próprio mercado embute hoje para daqui a hm meses."""
    ln = (lambda r, m: np.log1p(r / 100 * m / 12)) if curva == "DOC" else (lambda r, m: m / 12 * np.log1p(r / 100))
    alvo = np.minimum(mats + hm, mats[-1])                  # sem vértice além de 108m: trunca
    f = ln(np.interp(mats + hm, mats, y), mats + hm) - ln(np.interp(hm, mats, y), hm)
    f = np.expm1(f) * 12 / mats * 100 if curva == "DOC" else np.expm1(f * 12 / mats) * 100
    return np.where(alvo == mats + hm, f, np.nan)


def carac(F):
    """Fatores e suas variações em 1, 3 e 6 meses."""
    d = lambda k: np.vstack([np.full((k, 3), np.nan), F[k:] - F[:-k]])
    return np.hstack([F, d(21), d(63), d(126)])


def origem(a):
    Y, F, L, mats, t, curva = a
    y0, F, r = Y[t], F[:t + 1], {}
    ajuste = y0 - L @ F[-1]                 # erro de ajuste de hoje, mantido na previsão
    A = np.column_stack([np.ones(t), F[:-1]])
    B = np.linalg.lstsq(A, F[1:], rcond=None)[0]
    X7, y7 = lags(F), F[P:]
    arv = [DecisionTreeRegressor(random_state=0, **HP[j]).fit(X7, y7[:, j]) for j in range(3)]
    x = np.array([F[t - k + 1, j] for j in range(3) for k in range(1, P + 1)])
    it, C = {}, carac(F)
    for h in range(1, max(HS) + 1):
        n = [m.tree_.predict(x[None].astype(np.float32))[0, 0] for m in arv]
        for j in range(3):
            x[j * P + 1:(j + 1) * P] = x[j * P:(j + 1) * P - 1].copy(); x[j * P] = n[j]
        if h in HS: it[h] = np.array(n)
    for h, hm in HS.items():
        ar = []
        for j in range(3):
            c, b = np.linalg.lstsq(A[:, [0, j + 1]], F[1:, j], rcond=None)[0]
            ar.append(c * (1 - b ** h) / (1 - b) + b ** h * F[-1, j])
        f = F[-1]
        for _ in range(h): f = B[0] + f @ B[1:]
        r["Passeio aleatório", h] = y0
        r["Forward", h] = forward(y0, mats, hm, curva)
        r["Diebold-Li AR", h] = L @ np.array(ar)
        r["Diebold-Li VAR", h] = L @ f
        r["Árvore (tese)", h] = L @ it[h]
        r["Média histórica", h] = Y[:t + 1].mean(0)
        Xt, D = C[126:-h], F[126 + h:] - F[126:-h]          # alvo: variação dos fatores em h
        for nome, m in (("Ridge", make_pipeline(StandardScaler(), Ridge(1000))),
                        ("Floresta", RandomForestRegressor(200, min_samples_leaf=60, max_features=.5,
                                                           max_samples=.3, random_state=0))):
            r[nome, h] = L @ (F[-1] + m.fit(Xt, D).predict(C[-1:])[0]) + ajuste
        r["Combinação PA+DL", h] = (y0 + r["Diebold-Li AR", h] + ajuste) / 2
    return t, r


def rodar(curva, ex):
    mats = MATS_DE[curva]
    Y = painel(curva, mats)
    lam = melhor_lambda(Y.loc[:INICIO], mats)
    V, L, F = Y.to_numpy(), cargas(lam, mats), fatores(Y, lam, mats)
    t0 = Y.index.searchsorted(pd.Timestamp(INICIO))
    ts = sorted({*range(t0, len(Y) - min(HS), 21), len(Y) - 1})
    res = dict(ex.map(origem, [(V, F, L, mats, t, curva) for t in ts]))
    linhas = [(curva, h, m, Y.index[t], k, p, V[t + h][i] if t + h < len(V) else np.nan)
              for t, r in res.items() for (m, h), v in r.items() for i, (k, p) in enumerate(zip(mats, v))]
    print(curva, "obs", len(Y), Y.index[0].date(), Y.index[-1].date(), "lambda", round(lam, 4), "origens", len(ts), flush=True)
    return pd.DataFrame(linhas, columns="curva h modelo origem mat prev real".split())


if __name__ == "__main__":
    curvas = sys.argv[1:] or list(MATS_DE)
    with ProcessPoolExecutor(10) as ex:
        for c in curvas:
            rodar(c, ex).to_parquet(f"{__file__.rsplit('/', 1)[0]}/dados/prev_{c}.parquet")
