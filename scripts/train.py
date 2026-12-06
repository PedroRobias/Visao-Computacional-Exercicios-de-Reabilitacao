"""Passo 2: treina o modelo e avalia (rede, método de referência DTW e baselines).

Exemplos:
    python scripts/train.py --manifest manifest.csv --root D:/KeraalDataset --run-name cnn_sujeito
    python scripts/train.py --manifest manifest.csv --root D:/KeraalDataset --protocol keraal --run-name cnn_keraal
    python scripts/train.py ... --model lstm --run-name lstm_sujeito      # baseline recorrente
    python scripts/train.py ... --cv 5                                    # validação cruzada por participante

Protocolos:
  subject : divide TODOS os participantes rotulados em treino/validação/teste (sem mistura de pessoas).
  keraal  : como no artigo do KERAAL: treina com erros simulados (grupo 3) e testa nos pacientes/adultos
            anotados por médicos (grupos 1A e 2A). É o teste mais difícil e mais honesto.
"""
import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import numpy as np

from keraal.config import BODY_PARTS, EXERCISES
from keraal.dataset import class_balance, load_recordings, split_by_subject, split_keraal_protocol
from keraal.manifest import read_manifest, summarize
from keraal.training import pick_device, run_experiment

ROOT = Path(__file__).resolve().parents[1]


def fmt(x):
    return "  n/d " if x is None or x != x else f"{x:6.3f}"


def print_result(res):
    print("\n=== Resultado no conjunto de TESTE ===")
    n = res["n_recordings"]
    print(f"gravações: treino {n['train']} | validação {n['val']} | teste {n['test']} | limiar escolhido na validação: {res['thr_inc']:.2f}")
    if "net" in res:
        for lvl in ("window_level", "recording_level"):
            m = res["net"][lvl]
            print(f"[rede {res['model']}] {lvl:<16} AUC {fmt(m['auc'])} | acc.balanceada {fmt(m['bal_acc'])} | F1 {fmt(m['f1'])}"
                  f" | acc {fmt(m['acc'])} (sempre-a-classe-comum: {fmt(m['acc_majority_baseline'])}) | n={m['n']}")
        print("Localização do erro (rede), só nas janelas incorretas com parte do corpo conhecida:")
        for k, v in res["net"]["body_part"].items():
            print(f"   {k:<9} suporte {v['support']:>5} | " + (f"AUC {fmt(v.get('auc'))} | F1 {fmt(v.get('f1'))}" if v["support"] else "sem exemplos"))
    ref = res.get("reference_dtw")
    if ref and "window_level" in ref:
        m = ref["window_level"]
        print(f"[referência DTW]       window_level     AUC {fmt(m['auc'])} | acc.balanceada {fmt(m['bal_acc'])} | F1 {fmt(m['f1'])}")
        for k, v in ref["body_part"].items():
            print(f"   {k:<9} suporte {v['support']:>5} | " + (f"AUC {fmt(v.get('auc'))} | F1 {fmt(v.get('f1'))}" if v["support"] else "sem exemplos"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="manifest.csv")
    ap.add_argument("--root", required=True, help="pasta raiz do dataset KERAAL")
    ap.add_argument("--run-name", default="run")
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--model", default="cnn1d", choices=["cnn1d", "lstm"])
    ap.add_argument("--protocol", default="subject", choices=["subject", "keraal"])
    ap.add_argument("--exercises", default=",".join(EXERCISES))
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--no-spans", action="store_true", help="ignora os trechos de erro; usa só o rótulo da gravação inteira")
    ap.add_argument("--min-overlap", type=float, default=0.25)
    ap.add_argument("--keep-best", action="store_true",
                    help="usa o modelo da época de menor perda de validação (padrão: modelo da última época)")
    ap.add_argument("--g3-weight", type=float, default=0.3,
                    help="peso das janelas do grupo 3 (erros simulados) na perda; 1 = igual aos pacientes")
    ap.add_argument("--exclude-groups", default="", help="grupos a tirar do treino/teste, ex.: 3 (só pacientes e saudáveis anotados: 1A,2A)")
    ap.add_argument("--cv", type=int, default=0, help="K>1: validação cruzada por participante (ignora --protocol)")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    device = pick_device(a.device)
    exercises = [e.strip().upper() for e in a.exercises.split(",") if e.strip()]
    rows = read_manifest(a.manifest)
    print(summarize(rows))
    recs = load_recordings(rows, a.root, cache_dir=Path(a.runs_dir) / "_cache", exercises=exercises)
    excl = {g.strip().upper() for g in a.exclude_groups.split(",") if g.strip()}
    if excl:
        recs = [r for r in recs if r.group.upper() not in excl]
        print(f"\nGrupos excluídos: {sorted(excl)}")
    n, pos = class_balance(recs)
    print(f"\n{n} gravações rotuladas carregadas ({pos} incorretas, {n - pos} corretas); dispositivo: {device}")
    if n == 0:
        raise SystemExit("Nenhuma gravação rotulada. Rode scripts/build_manifest.py e confira o relatório.")
    args = dict(epochs=a.epochs, batch=a.batch, lr=a.lr, window=a.window, stride=a.stride, patience=a.patience,
                seed=a.seed, use_spans=not a.no_spans, min_overlap=a.min_overlap, g3_weight=a.g3_weight, keep_best=a.keep_best)

    if a.cv and a.cv > 1:
        from sklearn.model_selection import GroupKFold

        groups = [r.subject_key for r in recs]
        k = min(a.cv, len(set(groups)))
        aucs = {"net_window": [], "net_rec": [], "ref_window": []}
        for fold, (tri, tei) in enumerate(GroupKFold(n_splits=k).split(recs, groups=groups)):
            tr = [recs[i] for i in tri]; te = [recs[i] for i in tei]
            tr, va, _ = split_by_subject(tr, val_frac=a.val_frac, test_frac=0.0, seed=a.seed + fold)
            print(f"\n##### Dobra {fold + 1}/{k} #####")
            _, _, _, res = run_experiment(a.model, tr, va, te, out_dir=None, device=device, args=args)
            print_result(res)
            aucs["net_window"].append(res["net"]["window_level"]["auc"])
            aucs["net_rec"].append(res["net"]["recording_level"]["auc"])
            aucs["ref_window"].append(res.get("reference_dtw", {}).get("window_level", {}).get("auc", float("nan")))
        print("\n=== Validação cruzada (AUC média ± desvio, ignorando dobras com uma só classe) ===")
        summary = {}
        for name, v in aucs.items():
            v = np.array(v, dtype=float)
            ok = v[~np.isnan(v)]
            summary[name] = {"mean": float(ok.mean()) if len(ok) else None, "std": float(ok.std()) if len(ok) else None, "folds_ok": int(len(ok))}
            print(f"  {name:<11} {ok.mean():.3f} ± {ok.std():.3f}  ({len(ok)}/{len(v)} dobras válidas)" if len(ok) else f"  {name:<11} n/d")
        out = Path(a.runs_dir) / a.run_name
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "cv_summary.json", "w", encoding="utf-8") as f:
            json.dump({"folds": k, "model": a.model, "summary": summary}, f, indent=2)
        return

    if a.protocol == "keraal":
        tr, va, te = split_keraal_protocol(recs, val_frac=0.2, seed=a.seed)
    else:
        tr, va, te = split_by_subject(recs, val_frac=a.val_frac, test_frac=a.test_frac, seed=a.seed)
    for name, part in (("treino", tr), ("validação", va), ("teste", te)):
        nn, pp = class_balance(part)
        print(f"  {name:<10}: {nn:>4} gravações, {pp:>4} incorretas, {len({r.subject_key for r in part})} participantes")
    if not te or len({r.inc for r in te}) < 2:
        print("  AVISO: o teste não tem as duas classes; AUC e acurácia balanceada ficam indefinidas. Tente outra --seed.")

    out = Path(a.runs_dir) / a.run_name
    _, _, _, res = run_experiment(a.model, tr, va, te, out_dir=out, device=device, args=args)
    print_result(res)
    print(f"\nSalvo em: {out}  (model.pt, reference.pkl, metrics.json, curvas.png, split.json)")


if __name__ == "__main__":
    main()
