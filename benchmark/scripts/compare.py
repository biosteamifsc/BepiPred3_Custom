"""Compare two BepiPred-3.0 raw_output.csv files residue by residue."""
import sys, itertools
import numpy as np
import pandas as pd

COLS = ["Accession", "Residue", "BepiPred-3.0 score", "BepiPred-3.0 linear epitope score"]
THRESH = 0.1512   # BepiPred-3.0 default variable threshold


def load(path):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df["row"] = df.groupby("Accession").cumcount()
    return df.set_index(["Accession", "row"]).sort_index()


def compare(name_a, path_a, name_b, path_b):
    a, b = load(path_a), load(path_b)
    print(f"\n### {name_b}  vs  {name_a} (referencia) ###")
    if len(a) != len(b):
        print(f"  ATENCAO: numero de residuos difere: {len(a)} vs {len(b)}")
    idx = a.index.intersection(b.index)
    a, b = a.loc[idx], b.loc[idx]
    print(f"  residuos comparados: {len(idx)}   proteinas: {a.index.get_level_values(0).nunique()}")

    mism = (a["Residue"].values != b["Residue"].values).sum()
    print(f"  residuos (letra) divergentes: {mism}")

    for col, label in (("BepiPred-3.0 score", "score"),
                       ("BepiPred-3.0 linear epitope score", "linear score")):
        x = a[col].values.astype(np.float64)
        y = b[col].values.astype(np.float64)
        d = np.abs(x - y)
        flip = ((x >= THRESH) != (y >= THRESH)).sum()
        print(f"  {label:13s} max|delta|={d.max():.3e}  media|delta|={d.mean():.3e}  "
              f"p99={np.percentile(d, 99):.3e}  r={np.corrcoef(x, y)[0,1]:.8f}")
        print(f"  {label:13s} residuos que trocam de classe em {THRESH}: {flip} "
              f"({100.0*flip/len(x):.4f}%)")

    # Overlap of the top-20% epitope candidates, per protein: this is what the
    # downstream EpiBuilder selection actually consumes.
    jac = []
    for acc, grp_a in a.groupby(level=0):
        grp_b = b.loc[acc]
        s_a = grp_a["BepiPred-3.0 score"].values
        s_b = grp_b["BepiPred-3.0 score"].values
        k = max(1, round(0.2 * len(s_a)))
        ta = set(np.argsort(-s_a, kind="stable")[:k].tolist())
        tb = set(np.argsort(-s_b, kind="stable")[:k].tolist())
        jac.append(len(ta & tb) / len(ta | tb))
    jac = np.array(jac)
    print(f"  Jaccard do top-20% por proteina: media={jac.mean():.4f}  min={jac.min():.4f}  "
          f"proteinas identicas={int((jac==1.0).sum())}/{len(jac)}")


if __name__ == "__main__":
    runs = dict(p.split("=", 1) for p in sys.argv[1:])
    ref_name = list(runs)[0]
    for name in list(runs)[1:]:
        compare(ref_name, runs[ref_name], name, runs[name])
