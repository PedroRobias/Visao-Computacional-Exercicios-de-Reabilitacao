"""Avaliação com calibração no MESMO ângulo, uma pessoa de fora por vez, limiar fixo em 0,5.

Para cada bloco (pessoa, exercício, câmera, orientação) as K primeiras repetições corretas servem de
referência (a mediana delas é subtraída de todas as repetições do bloco); elas saem do teste e do treino.
O modelo é uma regressão logística multiclasse por exercício (correta + erros), treinada nas outras pessoas.

  python scripts/rehab26_yolo_eval.py --table runs/yolo/t_coco_mp.npz --K 1 3
  python scripts/rehab26_yolo_eval.py --table A.npz --only-keys-of B.npz   (mesmo conjunto de amostras que B)
  python scripts/rehab26_yolo_eval.py --table A.npz --no-cal               (sem calibração, para comparar)
"""
import argparse
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from sklearn.decomposition import PCA  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from rehab26_yolo import table  # noqa: E402


def make_model(pca):
    steps = [StandardScaler()]
    if pca:
        steps += [PCA(n_components=pca, random_state=0), StandardScaler()]
    steps.append(LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced"))
    return make_pipeline(*steps)


def prepare(T, K, calibrate):
    """Devolve (X, índices das amostras avaliáveis) com as características já centradas na referência."""
    n = len(T["x"]); X = T["x"].astype(np.float64).copy(); use = np.ones(n, bool)
    if not calibrate:
        return X, use
    blocks = defaultdict(list)
    for i in range(n):
        blocks[(T["person"][i], T["exercise"][i], int(T["cam"][i]), int(T["orientation"][i]))].append(i)
    use[:] = False
    for b in blocks.values():
        b = sorted(b, key=lambda i: int(T["rep"][i]))
        ref = [i for i in b if T["inc"][i] == 0][:K]
        if len(ref) < K:
            continue
        med = np.median(X[ref], 0); rs = set(ref)
        for i in b:
            if i not in rs:
                X[i] = X[i] - med; use[i] = True
    return X, use


def evaluate(T, K, calibrate=True, tau=0.5, pca=None):
    X, use = prepare(T, K, calibrate)
    people = sorted(set(T["person"])); rec = []
    for ex in sorted(set(T["exercise"])):
        for te in people:
            tr = np.where(use & (T["exercise"] == ex) & (T["person"] != te))[0]
            ts = np.where(use & (T["exercise"] == ex) & (T["person"] == te))[0]
            if len(tr) == 0 or len(ts) == 0:
                continue
            m = make_model(pca).fit(X[tr], T["label"][tr])
            P = m.predict_proba(X[ts]); cl = list(m.classes_); ic = cl.index("CORRECT")
            for i, q in zip(ts, P):
                z = q.copy(); z[ic] = -1
                rec.append((int(T["inc"][i]), 1 - q[ic], cl[int(z.argmax())], T["label"][i], ex, abs(int(T["view"][i]))))
    return rec


def report(rec, tag, tau=0.5):
    y = np.array([r[0] for r in rec]); p = np.array([r[1] for r in rec])
    if len(set(y)) < 2:
        print(f"{tag}: dados insuficientes"); return
    yh = p >= tau
    tp = (yh & (y == 1)).sum(); fp = (yh & (y == 0)).sum(); fn = (~yh & (y == 1)).sum(); tn = (~yh & (y == 0)).sum()
    sens, spec = tp / (tp + fn), tn / (tn + fp); prec = tp / max(tp + fp, 1)
    w = (y == 1).sum() / (y == 0).sum(); pw = tp / max(tp + fp * w, 1e-9)
    f = lambda a, b: 2 * a * b / max(a + b, 1e-9)
    named = np.mean([(r[1] >= tau) and r[2] == r[3] for r in rec if r[0] == 1])
    print(f"{tag:34s} n={len(y):5d} (erros {y.mean()*100:2.0f}%) | AUC {roc_auc_score(y, p):.3f} | detectados {sens*100:3.0f}% | "
          f"boas intactas {spec*100:3.0f}% | F1 (erro) {f(prec, sens):.3f} | F1 (50% de erros) {f(pw, sens):.3f} | nome certo {named*100:3.0f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--K", type=int, nargs="+", default=[1, 3])
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--no-cal", action="store_true")
    ap.add_argument("--pca", type=int)
    ap.add_argument("--only-keys-of")
    a = ap.parse_args()
    T = table.load(a.table)
    if a.only_keys_of:
        other = set(table.load(a.only_keys_of)["key"]); m = np.array([k in other for k in T["key"]])
        T = {k: v[m] if getattr(v, "ndim", 0) > 0 and len(v) == len(m) else v for k, v in T.items()}
        print(f"restrito às {m.sum()} amostras que também estão em {a.only_keys_of}")
    print(f"tabela {a.table}: {len(T['x'])} amostras, dimensão {T['x'].shape[1]}, origem: {T['note']}")
    for K in ([0] if a.no_cal else a.K):
        rec = evaluate(T, K, calibrate=not a.no_cal, tau=a.tau, pca=a.pca)
        title = "sem calibração" if a.no_cal else f"calibrado, {K} repetição(ões)"
        print(f"\n=== {title} (mesmo ângulo, limiar {a.tau}) ===")
        report(rec, "todos", a.tau)
        for ex in sorted({r[4] for r in rec}):
            report([r for r in rec if r[4] == ex], ex, a.tau)
        report([r for r in rec if r[5] <= 15], "vista frontal", a.tau)


if __name__ == "__main__":
    main()
