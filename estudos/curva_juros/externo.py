"""Variáveis externas: juros dos EUA, risco-Brasil, VIX, dólar e petróleo.

Modelos FIXADOS ANTES de olhar os resultados (não acrescentar variantes depois):
  cupom   "EUA forward + spread"     cupom de hoje + mudança embutida na curva dos EUA
          "EUA forward + spread AR"  idem, com o spread Brasil-EUA revertendo à média (só o passado)
  todas   "Ridge externo"            variação dos fatores NS em função dos fatores + variáveis externas
  DI/real "Focus + prêmio externo"   prêmio do Focus previsto por ele mesmo + spread, VIX e juro de 10a

Defasagens: EUA e VIX valem no dia seguinte; dólar amplo e petróleo, 7 dias depois.
    python externo.py --baixar   # atualiza as séries (FRED)
    python externo.py            # refaz o teste
"""
import io, sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, requests
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from comparativo import HS, INICIO, MATS_DE, carac
from comparativo_focus import esperado, media
from curvas import painel, cargas, fatores, melhor_lambda
from focus import trajetorias

D = Path(__file__).parent / "dados"
EUA = {"DGS3MO": 3, "DGS1": 12, "DGS2": 24, "DGS5": 60, "DGS10": 120}
OUTRAS = ["VIXCLS", "DTWEXBGS", "DCOILBRENTEU"]


def baixar():
    def um(i):
        r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv", params=dict(id=i, cosd="2005-01-01"), timeout=60)
        r.raise_for_status()
        d = pd.read_csv(io.StringIO(r.text), na_values=".", index_col=0, parse_dates=True)
        return d.iloc[:, 0].dropna().rename(i)
    with ThreadPoolExecutor(4) as ex:
        pd.concat(ex.map(um, [*EUA, *OUTRAS]), axis=1, sort=True).to_parquet(D / "externo.parquet")


def externas(datas):
    """Séries nas datas do Brasil, só com o que já era público."""
    e = pd.read_parquet(D / "externo.parquet")
    pega = lambda s, lag: s.dropna().pipe(lambda z: z.set_axis(z.index + pd.Timedelta(days=lag))).reindex(datas, method="ffill")
    us = pd.concat([pega(e[k], 1) for k in EUA], axis=1).to_numpy()
    x = pd.concat([pega(e["VIXCLS"], 1), np.log(pega(e["DTWEXBGS"], 7)), np.log(pega(e["DCOILBRENTEU"], 7))], axis=1)
    x["BRL"] = np.log(pd.read_parquet(D / "ptax.parquet").valor.reindex(datas, method="ffill"))
    return us, x.set_axis(["vix", "dolar", "petroleo", "brl"], axis=1)


def curva_eua(us, m):
    return np.array([np.interp(m, list(EUA.values()), u) for u in us])


def fwd_eua(us, mats, hm):
    m = np.asarray(mats, float)
    return (curva_eua(us, m + hm) * (m + hm) - curva_eua(us, [hm]) * hm) / m


def ar(P, t, h, extra=None):
    """P(t+h) por MQO em P(t) e extras, por maturidade, só com pares já observados em t."""
    f = np.empty(P.shape[1])
    for j in range(P.shape[1]):
        A = np.column_stack([np.ones(len(P)), P[:, j]] + ([] if extra is None else [extra]))
        ok = np.isfinite(A).all(1); ok[t + 1 - h:] = False
        i = np.flatnonzero(ok)
        f[j] = A[t] @ np.linalg.lstsq(A[i], P[i + h, j], rcond=None)[0]
    return f


def rodar(c, so_hoje=False):
    mats = MATS_DE[c]; Yd = painel(c, mats); Y = Yd.to_numpy(); datas = Yd.index
    us, x = externas(datas)
    cup = painel("DOC", [60]).reindex(datas)[60].to_numpy()
    risco = cup - curva_eua(us, [60])[:, 0]
    lam = melhor_lambda(Yd.loc[:INICIO], mats); L, F = cargas(lam, mats), fatores(Yd, lam, mats)
    niv = np.column_stack([x.vix, x.dolar, x.petroleo, x.brl, us[:, 4]])
    d63 = np.vstack([np.full((63, 5), np.nan), niv[63:] - niv[:-63]])
    Z = np.hstack([carac(F), np.column_stack([risco, x.vix, us[:, 2], us[:, 4] - us[:, 0]]), d63])
    ts = sorted({*range(datas.searchsorted(pd.Timestamp(INICIO)), len(Y) - min(HS), 21), len(Y) - 1})
    if so_hoje: ts = ts[-1:]
    if c == "DOC":
        base = curva_eua(us, mats)
    else:
        S, I, C = trajetorias(datas); X = esperado(c, S, I, C); base = media(X, 0, mats)
        ext = np.column_stack([risco, x.vix, us[:, 4]])
    P, linhas = Y - base, []
    for h, hm in HS.items():
        fut = fwd_eua(us, mats, hm) if c == "DOC" else media(X, hm, mats)
        for t in ts:
            m = make_pipeline(StandardScaler(), Ridge(1000)).fit(Z[126:t + 1 - h], F[126 + h:t + 1] - F[126:t + 1 - h])
            p = {"Ridge externo": Y[t] + L @ m.predict(Z[[t]])[0]}
            if c == "DOC":
                p["EUA forward + spread"] = fut[t] + P[t]
                p["EUA forward + spread AR"] = fut[t] + ar(P, t, h)
            else:
                p["Focus + prêmio externo"] = fut[t] + ar(P, t, h, ext)
            real = Y[t + h] if t + h < len(Y) else np.full(len(mats), np.nan)
            linhas += [(c, h, n, datas[t], k, a, r) for n, q in p.items() for k, a, r in zip(mats, q, real)]
    R = pd.DataFrame(linhas, columns="curva h modelo origem mat prev real".split())
    if so_hoje: return R
    R.to_parquet(D / f"prev_externo_{c}.parquet")
    return c


def explicar():
    """Quanto das variações mensais (21 du, sem sobreposição) as variáveis externas explicam."""
    Y = {c: painel(c) for c in MATS_DE}; datas = Y["PRE"].index
    us, x = externas(datas); S, I, C = trajetorias(datas)
    alvo = {f"Cupom {k}m": Y["DOC"][k] for k in (12, 24, 60)}
    for c in ("PRE", "DIC"):
        b = media(esperado(c, S, I, C), 0, np.array([24, 60]))
        for j, k in enumerate((24, 60)): alvo[f"Prêmio {'DI' if c == 'PRE' else 'real'} {k}m"] = Y[c][k] - b[:, j]
    R = pd.DataFrame({"juro EUA 5a": us[:, 3], "vix": x.vix, "dolar": x.dolar, "petroleo": x.petroleo, "brl": x.brl}, datas)
    dR = R.iloc[::21].diff().dropna(); Zs = (dR - dR.mean()) / dR.std()
    out = {}
    for n, s in alvo.items():
        dy = s.iloc[::21].diff().reindex(dR.index) * 100
        A = np.column_stack([np.ones(len(Zs)), Zs]); b = np.linalg.lstsq(A, dy, rcond=None)[0]
        out[n] = {**dict(zip(Zs.columns, b[1:])), "R2 %": 100 * (1 - ((dy - A @ b) ** 2).sum() / ((dy - dy.mean()) ** 2).sum())}
    print("Efeito contemporâneo, bps por 1 desvio-padrão mensal\n" + pd.DataFrame(out).T.round(1).to_string())
    risco = pd.Series(Y["DOC"][60].to_numpy() - us[:, 3], datas)
    e = requests.get("http://www.ipeadata.gov.br/api/odata4/ValoresSerie(SERCODIGO='JPM366_EMBI366')", timeout=40).json()["value"]
    e = pd.Series({pd.Timestamp(i["VALDATA"][:10]): i["VALVALOR"] for i in e}, dtype=float).reindex(datas).dropna()
    r = risco.reindex(e.index)
    print("spread cupom-EUA 5a x EMBI: correl. nível %.2f, variação 21du %.2f" % (r.corr(e), r.diff(21).corr(e.diff(21))),
          "| spread hoje %.2f p.p., média %.2f" % (risco.iloc[-1], risco.mean()))


if __name__ == "__main__":
    if "--baixar" in sys.argv: baixar(); sys.exit()
    explicar()
    with ProcessPoolExecutor(3) as ex: print(list(ex.map(rodar, MATS_DE)))
