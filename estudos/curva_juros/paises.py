"""A regra do Focus de backtest.py, sem nenhuma alteração, no México e na Colômbia.

Critério FIXADO ANTES: ganhar além de "sempre aplicado" nos dois países, inclusive de 2019 em diante.
Sinal, percentis, posse, vencimentos e custo vêm de backtest.py. Só muda o que o dado obriga:
  pesquisa   México: mediana da taxa de fondeo por trimestre, até 8 à frente (Banxico, CR168, desde 08/2010)
             Colômbia: mediana da taxa de política por mês, 11 a 24 à frente (BanRep, EME, 07/2014 a 06/2026)
             depois do último ponto repete o valor; usada só um mês após a divulgação
  curva      México: zero cupom montada com Cetes e Bonos M "on the run" (Banxico, CF300), flat forward
             Colômbia: Nelson-Siegel do BanRep, recuperada das taxas de 1, 5 e 10 anos (tau fixo de 3,7)
             nos dois, filtro causal de 60 bps contra a mediana de 5 pregões
  overnight  México: TIIE de fondeo (CF101) | Colômbia: IBR
Dados em dados_paises.zip: Z(m) = -ln(fator de desconto) em m = 0..108 meses, e "on" = overnight nominal, base 360.
    python paises.py
"""
import io, zipfile
from pathlib import Path
import numpy as np, pandas as pd
import backtest as b
from comparativo_focus import media

ZIP = Path(__file__).parent / "dados_paises.zip"
PAISES = {"México": ("mx", "Q"), "Colômbia": ("co", "M")}
CDIA = lambda x: np.log1p(np.asarray(x, float) / 36000) * 365          # nominal base 360 -> log a.a.
EA = lambda z: np.expm1(z) * 100


def ler(nome):
    with zipfile.ZipFile(ZIP) as z:
        return pd.read_parquet(io.BytesIO(z.read(nome + ".parquet")))


def preparar(sigla, freq):
    """Datas, sinal (forward - pesquisa, 12 meses à frente) e retorno de 21 pregões em bps por DV01."""
    K, P = ler(sigla + "_curva"), ler(sigla + "_pesquisa")
    dt, Z, on, V = K.index, K[[str(i) for i in range(109)]].to_numpy(float), CDIA(K.on), b.VENC
    S, n = np.full((len(dt), 121), np.nan), len(dt)
    ult = (P.index.to_period("M") + 2).start_time.searchsorted(dt, side="right") - 1
    for i in np.flatnonzero(ult >= 0):
        v = P.iloc[ult[i]].dropna(); q = P.index[ult[i]].to_period(freq)
        x = np.array([((q + int(h)).end_time.normalize() - dt[i]).days / 30.4375 for h in v.index]); ok = x > .5
        S[i] = np.interp(np.arange(121), np.r_[0, x[ok]], np.r_[on[i], CDIA(v)[ok]])
    S = EA(S); y = EA(Z[:, V] / (V / 12)); fw = EA((Z[:, V + b.HM] - Z[:, [b.HM]]) / (V / 12))
    sinal = fw - (y + media(S, b.HM, V) - media(S, 0, V))
    dias = np.diff(dt.values).astype("timedelta64[D]").astype(int)
    cdi = np.r_[0, np.cumsum(np.log1p(K.on.to_numpy()[:-1] / 36000 * dias))]
    r, i, m = np.full((n, len(V)), np.nan), np.arange(n - b.MES), b.MES
    passou = (dt[m:] - dt[:-m]).days.to_numpy() / (365 / 12)
    for j, k in enumerate(V):
        resta = k - passou; a = np.floor(resta).astype(int); w = resta - a
        fim = Z[i + m, a] * (1 - w) + Z[i + m, a + 1] * w
        r[:-m, j] = (Z[:-m, k] - fim - (cdi[m:] - cdi[:-m])) / (k / 12) * 1e4
    return dt, sinal, r


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    for nome, (sigla, freq) in PAISES.items():
        dt, s, r = preparar(sigla, freq)
        b.INICIO = str(dt[np.flatnonzero(np.isfinite(s).all(1))[0] + b.AQUEC].date())      # 504 pregões de histórico
        M = b.resumo(*b.rodar({"Pesquisa": s}, r, dt)); n = (len(dt) - dt.searchsorted(pd.Timestamp(b.INICIO))) // b.MES
        print(f"\n{nome}: {b.INICIO} a {dt[-1].date()}, ~{n} meses, erro-padrão do Sharpe {(12 / n) ** .5:.2f}. Em bps de taxa."
              "\n(a coluna 2012-18 começa na data de início do país)")
        print(M.round(2).to_string())
