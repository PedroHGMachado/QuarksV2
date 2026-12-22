"""Réplica de Almeida, Gomes, Leite e Vicente (WP 146 BCB, 2007): Diebold-Li em DI futuro.

Mesma janela (400 dias p/ escolher lambda, 134 fora da amostra) e os 4 critérios de lambda.
Acrescenta o passeio aleatório, que o artigo não reporta, e repete o exercício até 2026.
Diferença conhecida: o artigo usa os 12 primeiros vencimentos com >500 contratos; aqui, 12 prazos
fixos próximos dos prazos médios que ele informa (o TaxaSwap não traz volume).
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar

D = Path(__file__).parent / "dados"
DU = np.array([13, 34, 55, 90, 129, 190, 255, 320, 391, 460, 530, 610])
SEIS = [0, 2, 4, 6, 8, 11]                       # prazos das Tabelas 4 a 6
HS = (1, 5, 21)
GRADE = np.geomspace(.3, 40, 60)                 # lambda ao ano
T1 = [1.8610, 2.5831, 5.5288, 14.8119]
T3 = [[11.18, 33.67, 106.22], [10.57, 31.99, 106.34], [15.20, 30.73, 86.64], [24.10, 39.14, 73.10]]


def painel_du():
    arq = D / "painel_wp146.parquet"
    brutos = sorted((D / "brutos").glob("*.parquet"))
    if arq.exists() and arq.stat().st_mtime > max(b.stat().st_mtime for b in brutos):
        return pd.read_parquet(arq)
    d = pd.concat(pd.read_parquet(b, filters=[("curva", "==", "PRE")]) for b in brutos)
    p = {}
    for t, g in d.sort_values("du").groupby("data"):
        g = g.drop_duplicates("du")              # flat forward: log do fator é linear entre vértices
        p[t] = np.expm1(np.interp(DU, g.du, g.du / 252 * np.log1p(g.taxa / 100)) * 252 / DU) * 100
    p = pd.DataFrame(p, index=DU.astype(str)).T
    p.index = pd.to_datetime(p.index)
    p.sort_index().to_parquet(arq)
    return p.sort_index()


def cargas(l):
    x = l * DU / 252
    s = (1 - np.exp(-x)) / x
    return np.column_stack([np.ones_like(x), s, s - np.exp(-x)])


def erros(Y, l, h):
    """Erros (bps) por data-alvo; AR(1) direto em h, reestimado todo dia com dados até a origem."""
    L = cargas(l); F = Y @ np.linalg.pinv(L).T
    x, y = F[:-h], F[h:]
    n = np.arange(1, len(x) + 1)[:, None]
    mx, my = x.cumsum(0) / n, y.cumsum(0) / n
    with np.errstate(all="ignore"):
        b = ((x * y).cumsum(0) / n - mx * my) / ((x * x).cumsum(0) / n - mx ** 2)
    c = my - b * mx
    E = np.full_like(Y, np.nan)
    o = np.arange(h + 20, len(Y) - h)            # origem t usa pares até t-h
    E[o + h] = ((c[o - h] + b[o - h] * F[o]) @ L.T - Y[o + h]) * 100
    return E


def rmse(E, a, b):
    """média entre prazos do RMSE nos dias a..b (contagem do artigo, a partir de 1)."""
    return np.sqrt((E[a - 1:b] ** 2).mean(0))


def lambdas(Y):
    A = Y[:400]
    sse = lambda l: ((A - A @ np.linalg.pinv(cargas(l)).T @ cargas(l).T) ** 2).sum()
    fs = [sse] + [lambda l, h=h: rmse(erros(A, l, h), 301, 400).mean() for h in HS]
    out = []
    for f in fs:
        i = int(np.argmin([f(l) for l in GRADE]))
        out.append(minimize_scalar(f, bounds=(GRADE[max(i - 1, 0)], GRADE[min(i + 1, 59)]), method="bounded").x)
    return out


def rw(Y, h):
    E = np.full_like(Y, np.nan); E[h:] = (Y[:-h] - Y[h:]) * 100
    return E


if __name__ == "__main__":
    P = painel_du(); A = P.loc["2004-11-04":"2006-12-28"]; Y = A.to_numpy(); n = len(Y)
    print("dias", n, "| artigo 534 | dia 400:", A.index[399].date(), "| artigo 14/06/2006")
    ls = lambdas(Y)
    t = pd.DataFrame({"lambda": ls, "artigo": T1}, index=["1 ajuste", "2 prev 1d", "3 prev 1sem", "4 prev 1mês"])
    for nome, lam in (("meu lambda", ls), ("lambda do artigo", T1)):
        for j, h in enumerate(HS):
            t[f"{h}d {nome}"] = [rmse(erros(Y, l, h), 401, n).mean() for l in lam]
    for j, h in enumerate(HS):
        t[f"{h}d publicado"] = [x[j] for x in T3]
    print(t.round(2).T.to_string())
    print("Passeio aleatório fora da amostra:", {h: round(rmse(rw(Y, h), 401, n).mean(), 2) for h in HS})
    print("\nPor prazo (du), fora da amostra, 21 dias | publicado crit. 1: 120 117 115 111 107 103; crit. 4: 73 84 90 88 79 63")
    print(pd.DataFrame([rmse(erros(Y, l, 21), 401, n)[SEIS] for l in ls] + [rmse(rw(Y, 21), 401, n)[SEIS]],
                       index=["crit 1", "crit 2", "crit 3", "crit 4", "PA"], columns=DU[SEIS]).round(1).to_string())

    # mesmo exercício em janelas sucessivas até hoje: 400 dias p/ estimar, 134 p/ testar
    V, S = P.to_numpy(), []
    for i in range(0, len(V) - 534 + 1, 134):
        W = V[i:i + 534]; l = lambdas(W)
        for h in HS:
            f = lambda E: (E[400:] ** 2).mean()
            S.append(dict(fim=P.index[i + 533], h=h, PA=f(rw(W, h)), crit1=f(erros(W, l[0], h)),
                          crit_h=f(erros(W, l[1 + HS.index(h)], h))))
    S = pd.DataFrame(S)
    print(f"\n{S.fim.nunique()} janelas sucessivas até {S.fim.max().date()} | RMSE bps")
    r = S.groupby("h")[["PA", "crit1", "crit_h"]].mean() ** .5
    for m in ("crit1", "crit_h"):
        r[f"{m} vence PA em"] = S.assign(v=S[m] < S.PA).groupby("h").v.sum()
    r["crit_h vence crit1 em"] = S.assign(v=S.crit_h < S.crit1).groupby("h").v.sum()
    print(r.round(1).to_string())
