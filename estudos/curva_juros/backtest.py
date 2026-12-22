"""Backtest no DI: a diferença forward - modelo serve de sinal para posições de 1 e 3 meses?

FIXADO ANTES de ver os resultados (não ajustar depois):
  sinal     forward - modelo, 12 meses à frente, para DI de 12, 24 e 48 meses; 3 modelos de comparar.py
  regras    percentil   aplicado (+1) se o percentil do sinal >= 70, tomado (-1) se <= 30, fora no meio  [PRINCIPAL]
            só aplicar  +1 se >= 70, senão fora
            lado        +1 se o sinal é positivo, -1 se negativo
  percentil só contra o passado, desde meados de 2008; posições desde 2012
  posse     1 mês [PRINCIPAL]; 3 meses = três parcelas mensais
  execução  sinal do fechamento de um pregão, operação no fechamento do seguinte
  custo     1 bp de taxa por ponta, sobre a variação da posição
Resultado em bps de taxa (ganho acima do CDI dividido pela duration): 1 bp = o DV01 da posição.
Os três vencimentos têm o mesmo DV01 e entram com 1/3 cada. Referência: sempre aplicado.

A data de início do mês é arbitrária: os números são a média das 21 possíveis (fases).
p acaso: desloca o sinal no tempo contra os retornos; "p família" corrige por escolher o melhor dos 18 casos.
    python backtest.py
"""
from pathlib import Path
import numpy as np, pandas as pd
from comparativo import INICIO, forward
from comparativo_focus import media
from curvas import MATS, painel, cargas, fatores, melhor_lambda
from focus import taxa_curta, trajetorias
from premio import curva_mensal

D = Path(__file__).parent / "dados"
VENC, HM, H, MES = np.array([12, 24, 48]), 12, 252, 21
AQUEC = 504                     # pregões antes do primeiro sinal
CUSTO = 1.0
REGRAS = {"percentil": lambda s, p: (p >= .7) * 1. - (p <= .3), "só aplicar": lambda s, p: (p >= .7) * 1.,
          "lado": lambda s, p: np.sign(s)}


def sinais(Yd):
    """Forward - modelo por pregão [data x vencimento], cada linha só com dados até ela."""
    Y, j = Yd.to_numpy(), np.searchsorted(MATS, VENC)
    S, _, _ = trajetorias(Yd.index)
    hoje, fut = media(S, 0, MATS)[:, j], media(S, HM, MATS)[:, j]
    fw, y = np.array([forward(v, MATS, HM, "PRE")[j] for v in Y]), Y[:, j]
    n = np.arange(1, len(Y) + 1)[:, None]
    lam = melhor_lambda(Yd.loc[:INICIO]); L, F = cargas(lam), fatores(Yd, lam)
    dl = np.full(y.shape, np.nan)
    for t in range(AQUEC, len(Y)):
        f = []
        for k in range(3):
            a, b = np.linalg.lstsq(np.column_stack([np.ones(t), F[:t, k]]), F[1:t + 1, k], rcond=None)[0]
            f.append(a * (1 - b ** H) / (1 - b) + b ** H * F[t, k])
        dl[t] = (L @ np.array(f))[j]
    m = {"Focus": y + fut - hoje, "Focus + prêmio méd.": fut + (y - hoje).cumsum(0) / n, "Diebold-Li AR": dl}
    out = {}
    for k, v in m.items():
        s = fw - v; s[:AQUEC] = np.nan
        out[k] = s
    return out


def retornos(datas):
    """Aplicado por 21 pregões a partir de cada data: ganho acima do CDI / duration, em bps."""
    lp = -(curva_mensal().reindex(datas) * np.arange(1, 121)).to_numpy()           # log-preço, 1..120 meses
    cdi = np.r_[0, np.log1p(taxa_curta(datas).to_numpy() / 100).cumsum() / 252]    # 1o vértice da curva ~ CDI
    r = np.full((len(datas), len(VENC)), np.nan)
    r[:-MES] = lp[MES:, VENC - 2] - lp[:-MES, VENC - 1] - (cdi[MES:-1] - cdi[:-MES - 1])[:, None]
    return r / (VENC / 12) * 1e4


def carteira(pos, ret, posse, custo=CUSTO):
    """Série mensal da carteira. pos e ret: [mês x vencimento]."""
    if posse == 3: pos = (pos + np.vstack([pos[:1] * 0, pos[:-1]]) + np.vstack([pos[:2] * 0, pos[:-2]])) / 3
    giro = np.abs(np.diff(pos, axis=0, prepend=0))
    return (pos * ret - custo * giro).mean(1), giro.mean(1), np.abs(pos).mean()


def alfa(x, ref):
    """Ganho anual além da exposição média à referência e t (Newey-West, 3 defasagens)."""
    A = np.column_stack([np.ones(len(x)), ref]); b = np.linalg.lstsq(A, x, rcond=None)[0]
    g = A * (x - A @ b)[:, None]; V = g.T @ g
    for k in (1, 2, 3): c = g[k:].T @ g[:-k]; V += (1 - k / 4) * (c + c.T)
    B = np.linalg.inv(A.T @ A)
    return 12 * b[0], b[0] / np.sqrt((B @ V @ B)[0, 0])


def medidas(x, giro, expo, ref, anos):
    ac = np.r_[0, x.cumsum()]; a, t = alfa(x, ref) if x is not ref else (np.nan, np.nan)
    meio = anos < 2019
    sh = lambda z: z.mean() / z.std() * 12 ** .5
    return {"bps/ano": 12 * x.mean(), "vol": x.std() * 12 ** .5, "Sharpe": sh(x), "2012-18": sh(x[meio]), "2019-26": sh(x[~meio]),
            "perda máx.": (ac - np.maximum.accumulate(ac)).min(), "pior mês": x.min(), "% exposto": 100 * expo,
            "giro/ano": 12 * giro.mean(), "alfa": a, "t alfa": t}


def rodar(sig, ret, datas):
    """Médias das 21 fases por (modelo, regra, posse) e t de alfa com o sinal deslocado no tempo."""
    pct = {k: pd.DataFrame(s).expanding().rank(pct=True).to_numpy() for k, s in sig.items()}
    t0 = datas.searchsorted(pd.Timestamp(INICIO)); linhas, sorte = [], []
    for fase in range(MES):
        ts = np.arange(t0 + fase, len(datas) - MES, MES); R = ret[ts]; anos = datas[ts].year.to_numpy()
        ref = R.mean(1)
        linhas.append(("Sempre aplicado", "-", 1, fase, medidas(ref, np.zeros(len(ts)), 1., ref, anos)))
        for k in sig:
            for rg, f in REGRAS.items():
                pos = f(sig[k][ts - 1], pct[k][ts - 1])                            # sinal da véspera
                for posse in (1, 3):
                    linhas.append((k, rg, posse, fase, medidas(*carteira(pos, R, posse), ref, anos)))
                    if fase % 5 == 0:
                        sorte += [(k, rg, posse, fase, d, alfa(carteira(np.roll(pos, d, 0), R, posse)[0], ref)[1])
                                  for d in range(12, len(ts) - 12, 2)]
    T = pd.DataFrame([(*l[:4], *l[4].values()) for l in linhas], columns=["modelo", "regra", "posse", "fase", *linhas[0][4]])
    return T, pd.DataFrame(sorte, columns="modelo regra posse fase desloc t".split())


def resumo(T, sorte):
    K = ["modelo", "regra", "posse"]
    M = T.groupby(K, sort=False).mean().drop(columns="fase")
    M["Sharpe mín-máx"] = T.groupby(K).Sharpe.agg(lambda s: f"{s.min():.2f} a {s.max():.2f}")
    s = sorte.groupby([*K, "desloc"]).t.mean().unstack()                           # média das fases, como em M
    M["p acaso"] = [np.nan if i not in s.index else (s.loc[i].dropna() >= M.loc[i, "t alfa"]).mean() for i in M.index]
    mx = s.dropna(axis=1).max(axis=0)
    M["p família"] = [np.nan if i not in s.index else (mx >= M.loc[i, "t alfa"]).mean() for i in M.index]
    return M


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    Yd = painel("PRE"); datas = Yd.index
    sig, ret = sinais(Yd), retornos(datas)
    M = resumo(*rodar(sig, ret, datas))
    M.to_csv(D / "backtest.csv")
    fmt = {"bps/ano": 0, "vol": 0, "Sharpe": 2, "2012-18": 2, "2019-26": 2, "perda máx.": 0, "pior mês": 0, "% exposto": 0,
           "giro/ano": 1, "alfa": 0, "t alfa": 2, "p acaso": 2, "p família": 2}
    n = (len(datas) - datas.searchsorted(pd.Timestamp(INICIO))) // MES
    print(f"DI 12/24/48m, {INICIO[:4]} a {datas[-1]:%m/%Y}, ~{n} meses, custo {CUSTO:.0f} bp por ponta. Em bps de taxa.")
    print(f"Erro-padrão aproximado de um Sharpe nesta amostra: {(12 / n) ** .5:.2f}")
    print(M.round(fmt).to_string())
    t = len(datas) - 1
    print("\nSinal de hoje (percentil desde 2008):")
    print(pd.DataFrame({k: pd.DataFrame(s).rank(pct=True).iloc[t].to_numpy() * 100 for k, s in sig.items()}, index=[f"{m}m" for m in VENC]).round(0).T.to_string())
