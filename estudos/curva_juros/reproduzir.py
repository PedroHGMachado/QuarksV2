"""Réplica de Lorençoni Jr. (USP, 2024): DI, treino 24/05/2006-30/06/2020, teste até 28/12/2023.

Acrescenta à tese um competidor trivial (média histórica) e a árvore com previsão
direta em h, porque o texto não diz como a previsão de h dias é obtida.
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeRegressor
from curvas import MATS, painel, cargas, fatores, melhor_lambda

HS = (30, 180, 360)
P = 7
HP = [dict(max_depth=6, min_samples_split=21, min_samples_leaf=10),   # Tabela 4
      dict(max_depth=6, min_samples_split=5, min_samples_leaf=5),
      dict(max_depth=7, min_samples_split=5, min_samples_leaf=9)]
TESE = {  # RMSE publicado (Tabelas 6 e 7), maturidades 3, 12, 24, 60, 108
    30: dict(PA=[7.32, 8.84, 8.77, 8.02, 7.59], DL=[4.84, 8.69, 8.15, 7.41, 7.32], Arvore=[48.72, 25.66, 16.88, 9.88, 8.73]),
    180: dict(PA=[41.49, 36.64, 27.50, 20.28, 17.76], DL=[33.61, 30.29, 20.86, 13.42, 11.78], Arvore=[32.38, 27.88, 23.56, 17.70, 17.00]),
    360: dict(PA=[77.55, 63.13, 45.39, 33.16, 28.86], DL=[67.27, 53.33, 35.81, 24.08, 20.83], Arvore=[20.97, 32.88, 28.44, 25.22, 25.14])}


def lags(F, p=P):
    """linha i -> defasagens 1..p (f1.., f2.., f3..) da observação p+i."""
    n = len(F)
    return np.column_stack([F[p - k:n - k, j] for j in range(3) for k in range(1, p + 1)])


def origem(a):
    F, t = a                                   # informação até t, inclusive
    F = F[:t + 1]
    r = {}
    X, y = lags(F), F[P:]
    ult = np.array([F[t - k + 1, j] for j in range(3) for k in range(1, P + 1)])
    arv = [DecisionTreeRegressor(random_state=0, **HP[j]).fit(X, y[:, j]) for j in range(3)]
    x = ult.copy()
    for h in range(1, max(HS) + 1):            # árvore iterada
        n = [arv[j].tree_.predict(x[None].astype(np.float32))[0, 0] for j in range(3)]
        for j in range(3):
            x[j * P + 1:(j + 1) * P] = x[j * P:(j + 1) * P - 1].copy()
            x[j * P] = n[j]
        if h in HS:
            r["Arvore", h] = np.array(n)
    for h in HS:                               # árvore direta: alvo h dias à frente
        r["Arvore_direta", h] = np.array([
            DecisionTreeRegressor(random_state=0, **HP[j]).fit(X[:len(X) - h + 1], y[h - 1:, j])
            .predict(ult[None])[0] for j in range(3)])
        A = np.column_stack([np.ones(t), F[:-1]])
        ar = [np.linalg.lstsq(A[:, [0, j + 1]], F[1:, j], rcond=None)[0] for j in range(3)]
        r["DL", h] = np.array([c * (1 - b ** h) / (1 - b) + b ** h * F[-1, j] for j, (c, b) in enumerate(ar)])
        B = np.linalg.lstsq(A, F[1:], rcond=None)[0]
        f = F[-1]
        for _ in range(h):
            f = B[0] + f @ B[1:]
        r["DL_VAR", h] = f
        r["Media_hist", h] = F.mean(0)
    return t, r


if __name__ == "__main__":
    Y = painel("PRE").loc["2006-05-24":"2023-12-28"]
    tr = Y.loc[:"2020-06-30"]
    print("obs", len(Y), "| treino", len(tr), "| tese: 4357")
    print((tr / 100).agg(["mean", "std", "max", "min", "median"]).T.round(3).loc[[3, 12, 24, 60, 108]])
    lam = melhor_lambda(tr)
    print("lambda estimado", round(lam, 4), "| tese 0.1644")
    F, L, V = fatores(Y, lam), cargas(lam), Y.to_numpy()
    print("fatores (média treino)", (F[:len(tr)].mean(0) / 100).round(3), "| tese 0.120 -0.019")
    ts = range(len(tr) - 1, len(Y) - min(HS))
    with ProcessPoolExecutor(8) as ex:
        res = dict(ex.map(origem, [(F, t) for t in ts], chunksize=10))
    E = {}
    for h in HS:
        o = [t for t in ts if t + h < len(Y)]
        E["PA", h] = np.array([V[t] - V[t + h] for t in o]) * 100
        for m in ("DL", "DL_VAR", "Arvore", "Arvore_direta", "Media_hist"):
            E[m, h] = np.array([L @ res[t][m, h] - V[t + h] for t in o]) * 100
        sel = [3, 12, 24, 60, 108]
        ix = [list(MATS).index(s) for s in sel]
        tab = pd.DataFrame({m: np.sqrt((E[m, h] ** 2).mean(0))[ix] for m in
                            ("PA", "DL", "DL_VAR", "Arvore", "Arvore_direta", "Media_hist")}, index=sel)
        for m in TESE[h]:
            tab["tese_" + m] = TESE[h][m]
        tab["PA/tese"] = tab.PA / tab.tese_PA
        tab["Arv/tese"] = tab.Arvore / tab.tese_Arvore
        print(f"\nh={h}: {len(o)} previsões, alvos {Y.index[o[0]+h].date()} a {Y.index[o[-1]+h].date()} | RMSE bps")
        print(tab.round(1).to_string())
        s = np.array([L @ res[t]["Arvore", h] for t in o])
        print("previsão da árvore p/ 12m: min/média/máx", s[:, 3].min().round(2), s[:, 3].mean().round(2), s[:, 3].max().round(2))
    np.savez(__file__.replace("reproduzir.py", "dados/replica.npz"), **{f"{m}|{h}": e for (m, h), e in E.items()})
