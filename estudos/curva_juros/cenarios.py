"""Três cenários coerentes para DI e juro real, em 6 e 12 meses.

Base    trajetória mediana do Focus (por reunião até 2028, anual depois) + prêmio de prazo de hoje.
Corte   base + desvio médio observado quando a Selic ficou MAIS ABAIXO do que o Focus previa
        (terço inferior das surpresas em 12 meses, desde 2006).
Estresse  idem para o terço superior (Selic acima do previsto).
Os desvios de Selic, curva nominal e real saem dos mesmos episódios, por isso são coerentes entre si.
"""
import numpy as np, pandas as pd, requests
from comparativo import MATS_DE
from comparativo_focus import esperado, media
from copom import REUNIOES, tabela
from curvas import painel
from focus import N, trajetorias, taxa_curta

HM = {126: 6, 252: 12}
NOMES = {"corte": "Corte mais rápido", "base": "Base", "estresse": "Estresse"}


def trajetoria_atual(t, S, T, dif):
    """Selic mensal em degraus pelas reuniões; depois da última, pontos anuais do Focus."""
    s = S.copy() - dif
    meio = (np.arange(N) + .5) * 30.4375
    dias = np.array([(pd.Timestamp(d) - t).days for d in T["decisão"]])
    vig = np.searchsorted(dias, meio) - 1
    s[vig < 0] = S[0]
    dentro = (vig >= 0) & (meio <= dias[-1] + 45)
    s[dentro] = T.focus.to_numpy()[vig[dentro]] - dif
    return s


def montar():
    meta = float(requests.get("https://api.bcb.gov.br/dados/serie/bcdata.sgs.432/dados/ultimos/1?formato=json",
                              timeout=30).json()[0]["valor"])
    t, _, r0, T, _ = tabela(meta)
    P = {c: painel(c, MATS_DE[c]) for c in ("PRE", "DIC")}
    idx = P["PRE"].index; assert (idx == P["DIC"].index).all() and idx[-1] == t
    S, I, C = trajetorias(idx); curta = taxa_curta(idx).to_numpy()
    o = np.arange(0, len(idx) - 252, 21)                          # uma origem por mês
    surpresa = curta[o + 252] - S[o, 12]
    a, b = np.quantile(surpresa, [1 / 3, 2 / 3])
    grupo = {"corte": o[surpresa <= a], "estresse": o[surpresa >= b]}
    # desvio da taxa curta, mês a mês, em cada grupo
    caminho = {g: np.r_[0, [(curta[k + 21 * m] - S[k, m]).mean() for m in range(1, 13)]] for g, k in grupo.items()}
    ipca = {g: (I[k + 252, 0] - I[k, 12]).mean() for g, k in grupo.items()}
    s0 = trajetoria_atual(t, S[-1], T, meta - r0)
    out = []
    for c, Yd in P.items():
        mats, Y = MATS_DE[c], Yd.to_numpy()
        X = esperado(c, S, I, C); x0 = esperado(c, s0[None], I[[-1]], C[[-1]])
        hoje, h0 = media(X, 0, mats), media(x0, 0, mats)[0]
        for h, m in HM.items():
            fut = media(X, m, mats)
            base = Y[-1] + media(x0, m, mats)[0] - h0
            for g in NOMES:
                d = 0 if g == "base" else (Y[grupo[g] + h] - (Y[grupo[g]] + fut[grupo[g]] - hoje[grupo[g]])).mean(0)
                out += [(c, m, g, k, v) for k, v in zip(mats, base + d)]
            out += [(c, m, "hoje", k, v) for k, v in zip(mats, Y[-1])]
    return t, T, caminho, ipca, surpresa, pd.DataFrame(out, columns="curva h cenario mat taxa".split())


if __name__ == "__main__":
    t, T, caminho, ipca, sur, R = montar()
    print(f"Curva de {t.date()} | {len(sur)} origens mensais | surpresa da Selic em 12m: "
          f"terços em {np.quantile(sur, 1/3):.2f} e {np.quantile(sur, 2/3):.2f} p.p.")
    sel = pd.DataFrame({"embutida na curva": T.embutida, "base": T.focus})
    for g in caminho:
        mes = [(pd.Timestamp(d) - t).days / 30.4375 for d in T["decisão"]]
        sel[g] = [f + np.interp(m, range(13), caminho[g]) if m <= 12.5 else np.nan for f, m in zip(T.focus, mes)]
    print("\nSelic após cada reunião\n" + sel[["embutida na curva", "corte", "base", "estresse"]].iloc[:8].round(2).to_string())
    print("Desvio do IPCA esperado p/ o ano corrente, 12m à frente:", {k: round(v, 2) for k, v in ipca.items()})
    W = R.pivot_table(index=["curva", "h", "mat"], columns="cenario", values="taxa")[["hoje", "corte", "base", "estresse"]]
    n, r = (W.xs(c) for c in ("PRE", "DIC"))
    for nome, w in (("DI x pré", n), ("Juro real (DI x IPCA)", r),
                    ("Inflação implícita", ((1 + n / 100) / (1 + r / 100) - 1).dropna() * 100)):
        print(f"\n{nome}, % a.a.\n" + w[w.index.get_level_values("mat").isin([12, 24, 36, 60, 84])].round(2).to_string())
    R.to_csv(__file__.replace("cenarios.py", "dados/cenarios.csv"), index=False)
