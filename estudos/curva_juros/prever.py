"""Projeção de hoje para as três curvas, com o erro histórico de cada previsão.

    python baixar_dados.py && python focus.py && python externo.py --baixar && python prever.py
A faixa é ±1 RMSE do teste 2012-2026 (exige comparativo.py, comparativo_focus.py, premio.py e externo.py já rodados).
"""
from pathlib import Path
import numpy as np, pandas as pd
from comparativo import HS, MATS_DE
from comparativo_focus import previsoes
from curvas import painel
import externo, premio

D = Path(__file__).parent / "dados"
NOMES = {"PRE": "DI x pré", "DOC": "Cupom cambial limpo", "DIC": "Juro real (DI x IPCA)"}
ESCOLHA = {"PRE": dict.fromkeys(HS, "Média Forward+Focus"), "DOC": dict.fromkeys(HS, "EUA forward + spread"),
           "DIC": dict.fromkeys(HS, "Focus + prêmio AR")}

for c, mats in MATS_DE.items():
    Y = painel(c, mats)
    arqs = [D / f"{a}_{c}.parquet" for a in ("prev", "prev_focus", "prev_premio", "prev_externo")]
    hist = pd.concat(pd.read_parquet(a) for a in arqs if a.exists())      # nem toda curva tem todos
    hist = hist[hist.real.notna()]
    atual = {"PRE": lambda: previsoes("PRE", [len(Y) - 1]), "DIC": lambda: premio.rodar("DIC", so_hoje=True),
             "DOC": lambda: externo.rodar("DOC", so_hoje=True)}[c]()
    t = pd.DataFrame({"hoje": Y.iloc[-1].map("{:.2f}".format)})
    for h, m in HS.items():
        n = ESCOLHA[c][h]
        p = atual[(atual.h == h) & (atual.modelo == n)].set_index("mat").prev
        e = hist[(hist.h == h) & (hist.modelo == n)]
        rmse = ((e.prev - e.real) ** 2).groupby(e.mat).mean() ** .5
        t[f"{m}m [{n}]"] = [f"{p[k]:.2f} ±{rmse.get(k, np.nan):.2f}" for k in mats]
    print(f"\n{NOMES[c]} | {Y.index[-1].date()} | % a.a.\n{t.loc[[k for k in (3, 12, 24, 60, 84) if k in t.index]].to_string()}")
