"""Selic por reunião do Copom: o que a curva de DI embute contra o que o Focus espera.

O embutido inclui prêmio de risco: a diferença NÃO é só erro do mercado ou do Focus.
"""
import datetime as dt, io
from pathlib import Path
from urllib.parse import quote
import numpy as np, pandas as pd, requests

D = Path(__file__).parent / "dados"
# Decisão = 2o dia. 2027: calendário oficial (BCB, 23/06/2026). 2028: ainda não divulgado, aproximado.
REUNIOES = {f"R{i+1}/2027": d for i, d in enumerate(
    ["2027-01-27", "2027-03-17", "2027-04-28", "2027-06-16", "2027-08-04", "2027-09-22", "2027-10-27", "2027-12-08"])}
REUNIOES |= {k.replace("2027", "2028"): str((pd.Timestamp(v) + pd.Timedelta(days=364)).date()) for k, v in REUNIOES.items()}


def feriados(anos):
    out = []
    for a in anos:
        g, c, e = a % 19, a // 100, a % 100                     # Páscoa (Meeus)
        h = (19 * g + c - c // 4 - (c - (c + 8) // 25 + 1) // 3 + 15) % 30
        l = (32 + 2 * (c % 4) + 2 * (e // 4) - h - e % 4) % 7
        m = (g + 11 * h + 22 * l) // 451
        p = dt.date(a, (h + l - 7 * m + 114) // 31, (h + l - 7 * m + 114) % 31 + 1)
        out += [p + dt.timedelta(x) for x in (-48, -47, -2, 60)]
        out += [dt.date(a, *x) for x in ((1, 1), (4, 21), (5, 1), (9, 7), (10, 12), (11, 2), (11, 15), (12, 25))]
        if a >= 2024: out.append(dt.date(a, 11, 20))
    return np.array(out, "datetime64[D]")


FER = feriados(range(2004, 2045))


def du(a, b):
    return int(np.busday_count(np.datetime64(a, "D"), np.datetime64(b, "D"), holidays=FER))


def focus_reuniao():
    """Mediana e desvio por reunião na pesquisa mais recente."""
    ini = (pd.Timestamp.today() - pd.Timedelta(days=30)).date()
    r = requests.get("https://olinda.bcb.gov.br/olinda/servico/Expectativas/versao/v1/odata/ExpectativasMercadoSelic"
                     f"?$filter={quote(f'''Data ge '{ini}' and baseCalculo eq 0''')}&$format=text/csv", timeout=60)
    r.raise_for_status()
    d = pd.read_csv(io.StringIO(r.text), decimal=",")
    d = d[d.Data == d.Data.max()]
    return d.Data.iloc[0], d.set_index("Reuniao")[["Mediana", "Media", "DesvioPadrao"]]


def embutida(suave=.1):
    """Taxa de 1 dia após cada reunião, em degraus, ajustada aos vencimentos de DI1 (1o dia útil do mês)."""
    d = pd.read_parquet(sorted((D / "brutos").glob("*.parquet"))[-1], filters=[("curva", "==", "PRE")])
    t = pd.Timestamp(d.data.max()); d = d[d.data == d.data.max()].sort_values("du")
    venc = t + pd.to_timedelta(d.dc, unit="D")
    d = d.assign(venc=venc.values)
    d["contrato"] = [v == pd.Timestamp(np.busday_offset(np.datetime64(v.replace(day=1), "D"), 0, "forward", holidays=FER)) for v in d.venc]
    erro_du = max(abs(du(t, v) - x) for v, x in zip(d.venc, d.du) if v.year < 2044)
    reu = {k: du(t, v) + 1 for k, v in REUNIOES.items() if pd.Timestamp(v) >= t}      # vale no dia útil seguinte
    c = d[d.contrato & (d.du <= max(reu.values()) + 30)]
    b = np.r_[0, list(reu.values()), 10 ** 6]
    r0 = d.taxa.iloc[0]
    # dias de cada vencimento em cada trecho; 1o trecho é a taxa de 1 dia de hoje
    A = np.array([[max(0, min(n, b[i + 1]) - b[i]) for i in range(len(b) - 1)] for n in c.du]) / 252.
    y = c.du.to_numpy() / 252 * np.log1p(c.taxa.to_numpy() / 100)
    w = 1 / np.maximum(c.du.to_numpy() / 252, .05)
    r0l = np.log1p(r0 / 100); k = A.shape[1] - 1
    P = suave * np.diff(np.eye(k), 2, axis=0)
    x = np.linalg.lstsq(np.vstack([A[:, 1:] * w[:, None], P]), np.r_[(y - A[:, 0] * r0l) * w, np.zeros(len(P))], rcond=None)[0]
    fit = np.expm1((A @ np.r_[r0l, x]) / (c.du.to_numpy() / 252)) * 100
    return t, r0, pd.Series(np.expm1(x) * 100, reu.keys()), dict(erro_ajuste_bps=abs(fit - c.taxa).max() * 100, erro_du=erro_du, contratos=len(c))


def tabela(meta):
    data, f = focus_reuniao(); t, r0, e, diag = embutida()
    dif = meta - r0                                      # Selic meta - DI de 1 dia
    T = pd.DataFrame({"decisão": pd.Series(REUNIOES), "embutida": e + dif, "focus": f.Mediana, "desvio": f.DesvioPadrao}).loc[e.index]
    T["diferença"] = T.embutida - T.focus
    T["passo_curva"] = T.embutida.diff().fillna(T.embutida.iloc[0] - meta) * 100
    T["passo_focus"] = T.focus.diff().fillna(T.focus.iloc[0] - meta) * 100
    return t, data, r0, T, diag


if __name__ == "__main__":
    meta = float(requests.get("https://api.bcb.gov.br/dados/serie/bcdata.sgs.432/dados/ultimos/1?formato=json", timeout=30).json()[0]["valor"])
    t, data, r0, T, diag = tabela(meta)
    print(f"Curva {t.date()} | Focus {data} | Selic meta {meta} | DI 1 dia {r0} | {diag}")
    print(T.round(2).to_string())
