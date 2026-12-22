"""Prêmio de prazo variável no tempo, por dois caminhos independentes.

Focus  prêmio = taxa observada - média da trajetória da Selic (ou Selic - IPCA) esperada no Focus.
ACM    Adrian, Crump e Moench (2013): modelo afim estimado por regressões, só com a curva de DI.

python premio.py   # refaz o teste de previsão com prêmio variável e mostra o prêmio de hoje
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from comparativo import HS, INICIO, MATS_DE, forward
from comparativo_focus import esperado, media
from curvas import MATS, painel
from focus import trajetorias

D = Path(__file__).parent / "dados"
NM = 120                       # maturidades mensais 1..120
K = 4                          # componentes principais


def curva_mensal():
    """Log-taxas zero cupom (a.m.) por maturidade em meses de 21 du, flat forward."""
    arq = D / "painel_acm.parquet"
    brutos = sorted((D / "brutos").glob("*.parquet"))
    if arq.exists() and arq.stat().st_mtime > max(b.stat().st_mtime for b in brutos):
        return pd.read_parquet(arq)
    d = pd.concat(pd.read_parquet(b, filters=[("curva", "==", "PRE")]) for b in brutos)
    n, p = np.arange(1, NM + 1), {}
    for t, g in d.sort_values("du").groupby("data"):
        g = g.drop_duplicates("du")
        p[t] = np.interp(n * 21, g.du, g.du / 252 * np.log1p(g.taxa / 100)) / n
    p = pd.DataFrame(p, index=n.astype(str)).T
    p.index = pd.to_datetime(p.index)
    p = p.sort_index().loc["2006-05-24":]
    p.to_parquet(arq)
    return p


def acm(y, k=K):
    """y: [meses x NM] log-taxas a.m. Devolve fatores, dinâmica e cargas (com e sem preço de risco)."""
    n = np.arange(1, NM + 1)
    lp = -y * n                                               # log-preços
    med = y[:, 2:108].mean(0)
    U, s, W = np.linalg.svd(y[:, 2:108] - med, full_matrices=False)
    esc = s[:k] / np.sqrt(len(y))
    X = (y[:, 2:108] - med) @ W[:k].T / esc
    T = len(X) - 1
    A1 = np.column_stack([np.ones(T), X[:-1]])
    G = np.linalg.lstsq(A1, X[1:], rcond=None)[0]
    mu, Phi = G[0], G[1:].T
    v = X[1:] - A1 @ G
    Sig = v.T @ v / T
    r = y[:, 0]
    ns = np.r_[np.arange(5, 24, 3), np.arange(29, 108, 6)]    # maturidades dos retornos
    rx = lp[1:][:, ns - 1] - lp[:-1][:, ns] - r[:-1, None]    # compra n+1, vende n
    Z = np.column_stack([np.ones(T), v, X[:-1]])
    C = np.linalg.lstsq(Z, rx, rcond=None)[0]
    a, b, c = C[0], C[1:k + 1], C[k + 1:]
    s2 = ((rx - Z @ C) ** 2).mean()
    P = np.linalg.solve(b @ b.T, b)
    conv = np.einsum("in,ij,jn->n", b, Sig, b)
    l0 = P @ (a + .5 * (conv + s2))
    l1 = P @ c.T
    d = np.linalg.lstsq(np.column_stack([np.ones(T + 1), X]), r, rcond=None)[0]

    def cargas(l0, l1):
        A, B = np.zeros(NM + 1), np.zeros((NM + 1, k))
        for i in range(1, NM + 1):
            A[i] = A[i-1] + B[i-1] @ (mu - l0) + .5 * (B[i-1] @ Sig @ B[i-1] + (s2 if i > 1 else 0)) - d[0]
            B[i] = B[i-1] @ (Phi - l1) - d[1:]
        return -A[1:] / n, -B[1:] / n[:, None]
    return X, mu, Phi, cargas(l0, l1), cargas(np.zeros(k), np.zeros((k, k)))


anual = lambda z: np.expm1(z * 12) * 100


def prever_acm(y):
    """Previsões por horizonte nas MATS, mantendo o erro de ajuste de hoje; e prêmio de hoje."""
    X, mu, Phi, (A, B), (A0, B0) = acm(y)
    x, out = X[-1], {}
    aj = y[-1] - (A + B @ x)
    for i in range(1, 13):
        x = mu + Phi @ x
        if i in (1, 6, 12): out[i] = anual(A + B @ x + aj)[MATS - 1]
    premio = anual(A + B @ X[-1]) - anual(A0 + B0 @ X[-1])
    return out, premio[MATS - 1], np.abs(np.linalg.eigvals(Phi)).max(), 1e4 * 12 * np.abs(aj)[2:108].mean()


def rodar(c, so_hoje=False):
    mats = MATS_DE[c]
    Yd = painel(c, mats); Y = Yd.to_numpy(); datas = Yd.index
    S, I, C = trajetorias(datas); X = esperado(c, S, I, C)
    hoje = media(X, 0, mats); P = Y - hoje                    # prêmio pelo Focus
    ts = sorted({*range(datas.searchsorted(pd.Timestamp(INICIO)), len(Y) - min(HS), 21), len(Y) - 1})
    if so_hoje: ts = ts[-1:]
    M = curva_mensal().reindex(datas).to_numpy() if c == "PRE" else None
    linhas, prem = [], []
    for t in ts:
        ac = prever_acm(M[t % 21:t + 1:21]) if c == "PRE" else None
        if ac: prem.append((datas[t], *ac[1]))
        for h, hm in HS.items():
            x, z = P[:t + 1 - h], P[h:t + 1]                  # AR direto do prêmio, só com o passado
            b = ((x - x.mean(0)) * (z - z.mean(0))).sum(0) / ((x - x.mean(0)) ** 2).sum(0)
            b = np.clip(b, 0, 1)                              # entre média histórica (0) e prêmio de hoje (1)
            pr = z.mean(0) + b * (P[t] - x.mean(0))
            f = media(X[[t]], hm, mats)[0] + pr
            p = {"Focus + prêmio AR": f, "Forward + Focus prêmio AR": (forward(Y[t], mats, hm, c) + f) / 2}
            if ac:
                p["ACM"] = ac[0][hm]
                p["Média Fwd+Focus AR+ACM"] = (forward(Y[t], mats, hm, c) + f + ac[0][hm]) / 3
            real = Y[t + h] if t + h < len(Y) else np.full(len(mats), np.nan)
            linhas += [(c, h, n, datas[t], k, a, r) for n, q in p.items() for k, a, r in zip(mats, q, real)]
    R = pd.DataFrame(linhas, columns="curva h modelo origem mat prev real".split())
    if so_hoje: return R
    R.to_parquet(D / f"prev_premio_{c}.parquet")
    Pd = pd.DataFrame(P, datas, mats)
    return c, Pd, (pd.DataFrame(prem).set_index(0).set_axis(MATS, axis=1) if prem else None), (ac[2:] if ac else None)


if __name__ == "__main__":
    curva_mensal()
    with ProcessPoolExecutor(2) as ex:
        for c, P, A, diag in ex.map(rodar, ("PRE", "DIC")):
            sel = [k for k in (12, 24, 36, 60, 84) if k in P]
            print(f"\n{c}: prêmio pelo Focus (p.p.)")
            q = P[sel]
            print(pd.DataFrame({"hoje": q.iloc[-1], "média": q.mean(), "mín": q.min(), "máx": q.max(),
                                "percentil hoje": (q < q.iloc[-1]).mean() * 100}).T.round(2).to_string())
            if A is not None:
                print("ACM em tempo real, desde 2012 (p.p.)")
                print(pd.DataFrame({"hoje": A[sel].iloc[-1], "média": A[sel].mean(), "mín": A[sel].min(), "máx": A[sel].max()}).T.round(2).to_string())
                j = P.reindex(A.index)[sel]
                print("correlação Focus x ACM", j.corrwith(A[sel]).round(2).to_dict(), "| maior autovalor, erro de ajuste bps:", np.round(diag, 3))
            print("média anual, 60m:", P[60].groupby(P.index.year).mean().round(1).to_dict())
