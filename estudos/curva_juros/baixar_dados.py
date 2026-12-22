"""Baixa as curvas de referência da B3 (arquivo TaxaSwap, um por pregão).

PRE = DI x pré | DOC = cupom cambial limpo | DIC = DI x IPCA (juro real)
Retomável: cada ano vira dados/brutos/AAAA.parquet; rodar de novo só busca o que falta.
Os .ex_ são zips auto-extraíveis; aqui são lidos como zip, nunca executados.
"""
import argparse, io, sys, threading, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd, requests

URL = "https://www.b3.com.br/pesquisapregao/download?filelist=TS{:%y%m%d}.ex_"
CURVAS = {"PRE", "DOC", "DIC"}
DIR = Path(__file__).parent / "dados" / "brutos"

INTERVALO = 0.7                 # segundos entre requisições, somando todas as conexões
_trava, _proxima = threading.Lock(), [0.0]


def vez(pausa=0):
    """Fila única: espaça as requisições; pausa > 0 segura todas as conexões após um 429."""
    with _trava:
        agora = time.time()
        inicio = max(agora, _proxima[0])
        _proxima[0] = max(inicio + INTERVALO, agora + pausa)
    if not pausa:
        time.sleep(inicio - agora)


def ler(conteudo):
    z = zipfile.ZipFile(io.BytesIO(conteudo))
    if not z.namelist():
        return []                                   # feriado: zip vazio
    z = zipfile.ZipFile(io.BytesIO(z.read(z.namelist()[0])))
    out = []
    for l in z.read(z.namelist()[0]).decode("latin1").splitlines():
        c = l[21:26].strip()
        if c in CURVAS:
            out.append((l[11:19], c, int(l[41:46]), int(l[46:51]), int(l[51:66]) / 1e7))
    return out


def baixar(d):
    erro = None
    for i in range(6):
        try:
            vez()
            r = requests.get(URL.format(d), timeout=30)
            if r.status_code == 429:                # limite da B3: esperar o que ela pedir
                ra = r.headers.get("Retry-After", "")
                vez(max(int(ra) if ra.isdigit() else 0, 20 * (i + 1)))
                erro = RuntimeError("429 persistente")
                continue
            r.raise_for_status()
            return d, ler(r.content)
        except Exception as e:
            erro = e
            time.sleep(2 ** i)
    return d, erro


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inicio", default="2006-05-24")
    ap.add_argument("--fim", default=str(pd.Timestamp.today().date()))
    ap.add_argument("--conexoes", type=int, default=3)
    a = ap.parse_args()
    DIR.mkdir(parents=True, exist_ok=True)
    dias = pd.bdate_range(a.inicio, a.fim)
    falhas = 0
    with ThreadPoolExecutor(a.conexoes) as ex:
        for ano in sorted(set(dias.year), reverse=True):
            arq, vaz = DIR / f"{ano}.parquet", DIR / f"{ano}.vazios"
            velho = pd.read_parquet(arq) if arq.exists() else None
            feitos = set(velho.data.unique()) if velho is not None else set()
            vazios = set(vaz.read_text().split()) if vaz.exists() else set()
            falta = [d for d in dias[dias.year == ano]
                     if f"{d:%Y%m%d}" not in feitos | vazios]
            if not falta:
                continue
            linhas = []
            for d, r in ex.map(baixar, falta):
                if isinstance(r, Exception):
                    falhas += 1; print("FALHA", d.date(), repr(r)[:120])
                elif r:
                    linhas += r
                elif d < pd.Timestamp.today() - pd.Timedelta(days=5):
                    vazios.add(f"{d:%Y%m%d}")
            if linhas:
                n = pd.DataFrame(linhas, columns=["data", "curva", "dc", "du", "taxa"])
                pd.concat([velho, n]).sort_values(["data", "curva", "du"]).to_parquet(arq)
            vaz.write_text("\n".join(sorted(vazios)))
            print(ano, "buscados", len(falta), "vazios", len(vazios), flush=True)
    print("falhas:", falhas); sys.exit(bool(falhas))
