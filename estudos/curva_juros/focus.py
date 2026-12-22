"""Expectativas do Focus (BCB) convertidas em trajetórias mensais esperadas.

python focus.py   # baixa/atualiza Focus e PTAX em dados/
"""
import io
from pathlib import Path
from urllib.parse import quote
import numpy as np, pandas as pd, requests

DIR = Path(__file__).parent / "dados"
URL = "https://olinda.bcb.gov.br/olinda/servico/Expectativas/versao/v1/odata/ExpectativasMercadoAnuais"
DEFASAGEM = pd.Timedelta(days=7)   # a pesquisa só é divulgada na 2ª-feira seguinte
N = 121                            # meses à frente


def baixar():
    out = []
    for ind in ("Selic", "IPCA", "Câmbio"):
        f = quote(f"Indicador eq '{ind}' and Data ge '2005-12-01' and baseCalculo eq 0")
        r = requests.get(f"{URL}?$filter={f}&$format=text/csv&$select=Indicador,Data,DataReferencia,Mediana", timeout=90)
        r.raise_for_status()
        out.append(pd.read_csv(io.StringIO(r.text), decimal=","))
    pd.concat(out).to_parquet(DIR / "focus.parquet")
    px = []
    for a in range(2005, pd.Timestamp.today().year + 1, 5):
        r = requests.get("https://api.bcb.gov.br/dados/serie/bcdata.sgs.1/dados", timeout=60,
                         params=dict(formato="json", dataInicial=f"01/01/{a}", dataFinal=f"31/12/{a + 4}"))
        r.raise_for_status(); px += r.json()
    s = pd.DataFrame(px)
    s.index = pd.to_datetime(s.data, format="%d/%m/%Y")
    s.valor.astype(float).to_frame().to_parquet(DIR / "ptax.parquet")


def taxa_curta(datas):
    """Taxa de 1 dia útil do DI x pré: ponto de partida da trajetória da Selic."""
    d = pd.concat(pd.read_parquet(b, filters=[("curva", "==", "PRE"), ("du", "<=", 5)])
                  for b in sorted((DIR / "brutos").glob("*.parquet")))
    s = d.sort_values("du").groupby("data").taxa.first()
    s.index = pd.to_datetime(s.index)
    return s.reindex(datas).ffill()


def trajetorias(datas):
    """Por data, 3 matrizes [data x mês 0..120]: Selic, IPCA a.a. e desvalorização a.a. (%)."""
    arq = DIR / "focus.parquet"
    if not arq.exists(): baixar()
    d = pd.read_parquet(arq); d["Data"] = pd.to_datetime(d.Data)
    d["ano"] = d.DataReferencia.astype(int)
    g = {k: v.pivot_table(index="Data", columns="ano", values="Mediana") for k, v in d.groupby("Indicador")}
    ptax = pd.read_parquet(DIR / "ptax.parquet").valor
    curta, m = taxa_curta(datas), np.arange(N)
    S, I, C = (np.full((len(datas), N), np.nan) for _ in range(3))
    for i, t in enumerate(datas):
        frac = (t - pd.Timestamp(t.year, 1, 1)).days / 365.25
        ult = {k: v.loc[:t - DEFASAGEM].iloc[-1].dropna() for k, v in g.items()}
        ult = {k: v[v.index >= t.year] for k, v in ult.items()}
        fim = lambda v: (v.index.to_numpy() + 1 - t.year - frac) * 12     # meses até 31/12 de cada ano
        S[i] = np.interp(m, np.r_[0, fim(ult["Selic"])], np.r_[curta.iloc[i], ult["Selic"]])
        anos = t.year + (frac + (m + .5) / 12).astype(int)
        v = ult["IPCA"]; I[i] = v.reindex(range(t.year, t.year + 12)).ffill().bfill().loc[anos]
        v = ult["Câmbio"]
        x, y = np.r_[0, fim(v)], np.log(np.r_[ptax.loc[:t].iloc[-1], v])
        if len(x) > 2 and x[1] < 3: x, y = np.delete(x, 1), np.delete(y, 1)   # dez.: evita anualizar ruído
        C[i] = np.diff(np.interp(np.arange(N + 1), x, y), prepend=np.nan)[1:] * 1200
        C[i][m >= x[-1]] = (y[-1] - y[-2]) / (x[-1] - x[-2]) * 1200
    return S, I, C


if __name__ == "__main__":
    baixar(); print(pd.read_parquet(DIR / "focus.parquet").groupby("Indicador").Data.agg(["min", "max", "size"]))
