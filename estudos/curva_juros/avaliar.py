"""RMSE (bps), subperíodos, Diebold-Mariano (HLN) e Model Confidence Set, com e sem Focus."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from arch.bootstrap import MCS
from scipy.stats import t as tdist
D = Path(__file__).parent / "dados"
FX = {"curto (<=24m)": (0, 24), "longo (30-84m)": (30, 84)}


def dm(a, b, k):
    """p-valor bicaudal de igualdade de erro; variância de Bartlett com k defasagens."""
    d = (a - b).to_numpy(); n = len(d); u = d - d.mean()
    v = u @ u / n + 2 * sum((1 - j / (k + 1)) * (u[j:] @ u[:-j]) / n for j in range(1, k + 1))
    return 2 * tdist.sf(abs(d.mean() / np.sqrt(v / n)), n - 1)


if __name__ == "__main__":
    for c in sys.argv[1:] or ("PRE", "DOC", "DIC"):
        arqs = [D / f"prev{x}_{c}.parquet" for x in ("", "_focus", "_premio", "_externo")]
        d = pd.concat(pd.read_parquet(a) for a in arqs if a.exists())
        d = d[d.real.notna()]
        d["e2"] = ((d.prev - d.real) * 100) ** 2
        for h in (21, 126, 252):
            for n, (a, b) in FX.items():
                g = d[(d.h == h) & d.mat.between(a, b)]
                m = g.groupby(["origem", "modelo"]).e2.mean().unstack().dropna()
                t = pd.DataFrame({"RMSE": m.mean() ** .5, "2012-19": m[:"2019-12"].mean() ** .5,
                                  "2020-26": m["2020-01":].mean() ** .5})
                t["vs PA %"] = 100 * (t.RMSE / t.RMSE["Passeio aleatório"] - 1)
                k = max(1, int(1.5 * h / 21))
                for r, s in (("Passeio aleatório", "p PA"), ("Forward", "p Fwd")):
                    t[s] = [dm(m[x], m[r], k) if x != r else np.nan for x in m]
                mcs = MCS(m, size=.10, block_size=max(2, h // 21), reps=2000, seed=1); mcs.compute()
                t["MCS"] = ["sim" if x in mcs.included else "" for x in t.index]
                print(f"\n{c} h={h}du {n} | {len(m)} origens")
                print(t.sort_values("RMSE").round({"p PA": 3, "p Fwd": 3}).round({"RMSE": 1, "2012-19": 1, "2020-26": 1, "vs PA %": 1}).to_string())
