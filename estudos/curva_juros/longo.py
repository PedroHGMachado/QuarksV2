"""Horizontes longos: previsão das três curvas em 2, 3, 4 e 5 anos.

Origens mensais de 2012 em diante, só com dados disponíveis na origem. Vencimentos até 48 meses, para que
o forward caiba na curva de 108 meses em todos os horizontes. Modelos FIXADOS ANTES de olhar os resultados;
árvore, floresta e Ridge ficam fora: em 2012 não há histórico para treinar alvos de até 5 anos.

O Focus cobre 4 a 5 anos à frente; depois disso as trajetórias de focus.py repetem o último valor.
As previsões se sobrepõem quase por inteiro: o que conta é o número de janelas independentes, não de origens.
    python longo.py     # ~15 s; exige dados/ (não usa os arquivos prev_*)
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from comparativo import INICIO, MATS_DE, forward
from comparativo_focus import esperado, media
from curvas import painel, cargas, fatores, melhor_lambda
from externo import curva_eua, externas, fwd_eua
from focus import trajetorias

D = Path(__file__).parent / "dados"
HL = {504: 24, 756: 36, 1008: 48, 1260: 60}         # dias úteis: meses
FX = {"12-24m": (12, 24), "30-48m": (30, 48)}


def p_valor(d, k, sims=5000):
    """p bicaudal de média zero, Bartlett com k defasagens e valores críticos simulados.

    A simulação usa somas móveis de k choques, a mesma sobreposição das previsões. Com a t usual,
    20% a 45% dos testes sem efeito nenhum dariam p < 5%.
    """
    n = len(d); i = np.arange(n)
    W = np.clip(1 - np.abs(i[:, None] - i) / (k + 1), 0, None)
    def est(x):
        u = x - x.mean(1, keepdims=True)
        return np.abs(x.mean(1)) / np.sqrt(((u @ W) * u).sum(1) / n ** 2)
    s = np.random.default_rng(0).standard_normal((sims, n + k)).cumsum(1)
    z = est(s[:, k:] - s[:, :-k])
    return (z >= est(np.asarray(d)[None])[0]).mean()


def rodar(c, hs=HL):
    mats = MATS_DE[c]; Yd = painel(c, mats); Y = Yd.to_numpy(); datas = Yd.index
    S, I, C = trajetorias(datas); X = esperado(c, S, I, C); hoje = media(X, 0, mats)
    lam = melhor_lambda(Yd.loc[:INICIO], mats); L, F = cargas(lam, mats), fatores(Yd, lam, mats)
    us = externas(datas)[0] if c == "DOC" else None
    t0, linhas = datas.searchsorted(pd.Timestamp(INICIO)), []
    for h, hm in hs.items():
        fut = media(X, hm, mats)
        for t in sorted({*range(t0, len(Y) - h, 21), len(Y) - 1}):
            f = []
            for j in range(3):                      # AR(1) diário de cada fator, iterado h dias
                a, b = np.linalg.lstsq(np.column_stack([np.ones(t), F[:t, j]]), F[1:t + 1, j], rcond=None)[0]
                f.append(a * (1 - b ** h) / (1 - b) + b ** h * F[t, j])
            fw, fo = forward(Y[t], mats, hm, c), Y[t] + fut[t] - hoje[t]
            p = {"Passeio aleatório": Y[t], "Média histórica": Y[:t + 1].mean(0), "Diebold-Li AR": L @ np.array(f),
                 "Forward": fw, "Focus": fo, "Média Forward+Focus": (fw + fo) / 2,
                 "Focus + prêmio méd.": fut[t] + (Y[:t + 1] - hoje[:t + 1]).mean(0)}
            if c == "DOC":
                p["EUA forward + spread"] = Y[t] + fwd_eua(us[[t]], mats, hm)[0] - curva_eua(us[[t]], mats)[0]
            real = Y[t + h] if t + h < len(Y) else np.full(len(mats), np.nan)
            linhas += [(c, h, n, datas[t], k, a, r) for n, q in p.items() for k, a, r in zip(mats, q, real) if 12 <= k <= 48]
    return pd.DataFrame(linhas, columns="curva h modelo origem mat prev real".split())


def avaliar(d):
    c = d.curva.iloc[0]
    for h, hm in HL.items():
        for n, (a, b) in FX.items():
            g = d[(d.h == h) & d.mat.between(a, b) & d.real.notna()]
            m = (((g.prev - g.real) * 100) ** 2).groupby([g.origem, g.modelo]).mean().unstack()
            assert m.notna().all().all()
            meio = len(m) // 2; pa = m["Passeio aleatório"]
            vs = lambda x: 100 * ((x.mean() / x["Passeio aleatório"].mean()) ** .5 - 1)
            t = pd.DataFrame({"RMSE": m.mean() ** .5, "vs PA %": vs(m), "1ª metade": vs(m[:meio]), "2ª metade": vs(m[meio:])})
            t["p PA"] = [np.nan if x == pa.name else p_valor(m[x] - pa, hm) for x in m]
            print(f"\n{c} {hm // 12} anos, {n} | {len(m)} origens ({m.index[0]:%m/%Y} a {m.index[-1]:%m/%Y}), "
                  f"~{1 + (len(m) - 1) / hm:.1f} janelas independentes")
            print(t.sort_values("RMSE").round({"RMSE": 0, "vs PA %": 1, "1ª metade": 1, "2ª metade": 1, "p PA": 2}).to_string())
    u = d[(d.origem == d.origem.max()) & d.mat.isin([12, 24, 48])]
    print(f"\n{c}: projeção em {u.origem.iloc[0]:%d/%m/%Y}, % a.a. (colunas: horizonte em meses, vencimento)")
    print(u.assign(hm=u.h.map(HL)).pivot(index="modelo", columns=["hm", "mat"], values="prev").round(2).to_string())


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex:
        R = pd.concat(ex.map(rodar, MATS_DE), ignore_index=True)
    R.to_parquet(D / "prev_longo.parquet")
    for _, d in R.groupby("curva", sort=False): avaliar(d)
