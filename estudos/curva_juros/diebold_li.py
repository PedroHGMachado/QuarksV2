"""Réplica de Diebold e Li (2006, Journal of Econometrics): Treasuries, 1985:1-2000:12.

Dados: dados/FBFITTED.txt (página de F. Diebold, baixar pelo navegador).
Lambda 0,0609, janela recursiva desde 1985:1. O artigo descreve projeção direta (NS-AR, NS-VAR),
mas em 6 e 12 meses a forma iterada (sufixo -it) fica mais perto dos números publicados.
"""
from pathlib import Path
import numpy as np, pandas as pd

M = np.array([1, 3, 6, 9, 12, 15, 18, 21, 24, 30, 36, 48, 60, 72, 84, 96, 108, 120])
SEL = [3, 12, 36, 60, 120]
PUB = {(1, "NS-AR"): [.176, .236, .279, .292, .260], (1, "PA"): [.179, .241, .279, .276, .254],
       (6, "NS-AR"): [.517, .669, .750, .777, .721], (6, "PA"): [.605, .779, .879, .861, .758],
       (12, "NS-AR"): [.739, .841, .918, .978, .981], (12, "PA"): [1.019, 1.197, 1.237, 1.191, 1.052],
       (12, "NS-VAR"): [1.102, 1.293, 1.393, 1.385, 1.279]}


def ler():
    txt = (Path(__file__).parent / "dados" / "FBFITTED.txt").read_text()
    v = np.array(txt[txt.index("19700130"):].split(), float).reshape(-1, 19)
    return pd.DataFrame(v[:, 1:], index=pd.to_datetime(v[:, 0].astype(int).astype(str)).to_period("M"), columns=M)[M[1:]]


def erros(Y, inicio, h, modelo):
    """Erros por data-alvo, com a 1a data prevista em `inicio`."""
    m = Y.columns.to_numpy(); V = Y.to_numpy()
    x = .0609 * m; s = (1 - np.exp(-x)) / x
    L = np.column_stack([np.ones_like(x), s, s - np.exp(-x)])
    F = V @ np.linalg.pinv(L).T
    t0, E = Y.index.get_loc(pd.Period(inicio, "M")) - h, {}
    for t in range(t0, len(V) - h):
        if modelo == "PA":
            p = V[t]
        else:
            passo, vezes = (1, h) if modelo.endswith("-it") else (h, 1)
            X, Z = F[:t + 1 - passo], F[passo:t + 1]
            if "AR" in modelo and "VAR" not in modelo:
                B = np.array([np.linalg.lstsq(np.column_stack([np.ones(len(X)), X[:, j]]), Z[:, j], rcond=None)[0]
                              for j in range(3)])
                c, A = B[:, 0], np.diag(B[:, 1])
            else:
                B = np.linalg.lstsq(np.column_stack([np.ones(len(X)), X]), Z, rcond=None)[0]
                c, A = B[0], B[1:].T
            f = F[t]
            for _ in range(vezes):
                f = c + A @ f
            p = L @ f
        E[Y.index[t + h]] = V[t + h] - p
    return pd.DataFrame(E, index=m).T


if __name__ == "__main__":
    Y = ler(); print(Y.shape, Y.index[0], Y.index[-1])
    D = Y["1985-01":]
    r = lambda e: ((e ** 2).mean() ** .5)
    for (h, m), p in PUB.items():
        for v in ([m] if m == "PA" or h == 1 else [m, m + "-it"]):
            x = r(erros(D, "1994-01", h, v))[SEL]
            print(f"h={h:2d} {v:9s} meu {x.round(3).tolist()} | artigo {p} | dif. média {abs(x - p).mean():.3f}")
    for v in ("NS-AR", "NS-AR-it"):
        print(f"\n{v}: RMSE / RMSE do passeio aleatório por período (<1 = ganha), estimando desde 1970")
        a = {h: (erros(Y, "1981-01", h, v), erros(Y, "1981-01", h, "PA")) for h in (1, 6, 12)}
        t = {(h, f"{i}-{j}"): r(n[i:j])[SEL] / r(q[i:j])[SEL] for h, (n, q) in a.items() if h > 1
             for i, j in (("1981", "1987"), ("1988", "1993"), ("1994", "2000"), ("1981", "2000"))}
        print(pd.DataFrame(t).T.round(2).to_string())
