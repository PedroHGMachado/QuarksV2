"""Preço x modelos x risco: o que a curva embute, o que os modelos esperam e quanto se pode perder.

Posição analisada: travar hoje a taxa a termo que começa em h meses e dura m meses, aplicado (recebe a taxa).
Resultado em % do valor aplicado, na data de início; quem está tomado tem aproximadamente o sinal oposto.

1. Hoje      forward, diferença para cada modelo (p.p.), percentil dela desde 2012 e resultado se o modelo acertar.
2. Risco     o que aconteceu com a mesma posição desde 2006, inclusive a pior marcação a mercado no caminho.
3. Sinal     desde 2012, com que frequência o lado indicado pelo modelo (forward acima: aplicar) ganhou.

Sem custos, margem ou ajuste diário. As janelas se sobrepõem: ver a coluna "janelas". Não é recomendação.
    python comparar.py          # as três curvas; salva dados/comparar.csv
    python comparar.py PRE      # só o DI
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from comparativo import MATS_DE, forward
from curvas import painel
from longo import rodar

D = Path(__file__).parent / "dados"
HC = {252: 12, 504: 24, 756: 36, 1008: 48, 1260: 60}
VENC = [12, 24, 48]
MODELOS = ["Focus", "Focus + prêmio méd.", "Diebold-Li AR"]
NOMES = {"PRE": "DI x pré", "DOC": "Cupom cambial limpo", "DIC": "Juro real (DI x IPCA)"}


def resultado(c, trava, mercado, m):
    """% ganho por quem travou `trava` quando a taxa do período vai a `mercado`."""
    g = (lambda x: 1 + x / 100 * m / 12) if c == "DOC" else (lambda x: (1 + x / 100) ** (m / 12))
    return 100 * (g(trava) / g(mercado) - 1)


def caminho(c, Y, mats, t, h):
    """Resultado marcado a mercado a cada mês, de t até t+h. Linhas: meses; colunas: VENC."""
    j = np.searchsorted(mats, VENC)
    f = np.array([forward(Y[s], mats, (t + h - s) / 21, c)[j] for s in range(t, t + h + 1, 21)])
    return resultado(c, f[0], f, np.array(VENC))


def analisar(c):
    mats = MATS_DE[c]; Yd = painel(c, mats); Y = Yd.to_numpy()
    mods = MODELOS + (["EUA forward + spread"] if c == "DOC" else [])
    d = rodar(c, HC); d = d[d.mat.isin(VENC)]
    w = d.pivot(index=["h", "mat", "origem"], columns="modelo", values="prev")
    w["real"] = d.drop_duplicates(["h", "mat", "origem"]).set_index(["h", "mat", "origem"]).real
    linhas, sinal = [], []
    for h, hm in HC.items():
        cam = np.array([caminho(c, Y, mats, t, h) for t in range(0, len(Y) - h, 21)])     # [origem, mês, vencimento]
        acerto = {}
        for j, m in enumerate(VENC):
            x = todas = w.loc[h, m]; hoje, x = x.iloc[-1], x[x.real.notna()]
            fim, pior = cam[:, -1, j], cam[:, :, j].min(1)
            l = {"curva": c, "horizonte": hm, "venc": m, "forward": hoje.Forward}
            for n in mods:
                l[f"dif {n}"] = hoje.Forward - hoje[n]
                l[f"pct {n}"] = 100 * (todas.Forward - todas[n] <= hoje.Forward - hoje[n]).mean()
                l[f"ganho {n}"] = resultado(c, hoje.Forward, hoje[n], m)
            l |= {"RMSE fwd": ((x.Forward - x.real) ** 2).mean() ** .5, "médio": fim.mean(), "% ganhou": 100 * (fim > 0).mean(),
                  "5% piores": np.quantile(fim, .05), "pior final": fim.min(), "pior no caminho": pior.min(),
                  "janelas": 1 + (len(fim) - 1) / hm}
            linhas.append(l)
            res = resultado(c, x.Forward, x.real, m)
            for n in mods:
                lado = np.sign(x.Forward - x[n])
                acerto.setdefault(n, []).append((100 * (lado * res > 0).mean(), (lado * res).mean(), 100 * (lado > 0).mean()))
            acerto.setdefault("Sempre aplicado", []).append((100 * (res > 0).mean(), res.mean(), 100.))
        sinal += [(hm, n, *np.mean(v, 0)) for n, v in acerto.items()]
    return c, mods, pd.DataFrame(linhas), pd.DataFrame(sinal, columns=["horizonte", "modelo", "% acerto", "resultado médio %", "% aplicado"]), Yd.index[-1]


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    curvas = sys.argv[1:] or list(MATS_DE); tudo = []
    with ProcessPoolExecutor(3) as ex:
        for c, mods, T, S, data in ex.map(analisar, curvas):
            T = T.set_index(["horizonte", "venc"]); tudo.append(T.assign(data=data))
            print(f"\n===== {NOMES[c]} | {data:%d/%m/%Y} | horizonte e vencimento em meses")
            h = T[["forward"] + [f"{k} {n}" for k in ("dif", "pct", "ganho") for n in mods]].round(2)
            h[[f"pct {n}" for n in mods]] = h[[f"pct {n}" for n in mods]].round(0).astype(int)
            h.columns = pd.MultiIndex.from_tuples([("", "forward")] + [(k, n) for k in ("forward - modelo, p.p.", "percentil da diferença desde 2012", "resultado se o modelo acertar, %") for n in mods])
            print("\n1. Hoje\n" + h.to_string())
            print("\n2. Risco: aplicado nessa posição desde 2006, em % (RMSE em p.p., desde 2012)\n" + T.loc[:, "RMSE fwd":"janelas"].round(1).to_string())
            print("\n3. Sinal: seguir o modelo desde 2012 (média dos vencimentos)\n" + S.pivot(index="modelo", columns="horizonte").round(0).astype(int).to_string())
    pd.concat(tudo).reset_index().to_csv(D / "comparar.csv", index=False)
