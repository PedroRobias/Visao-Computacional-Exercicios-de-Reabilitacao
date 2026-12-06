"""Reavalia um modelo já treinado em outros grupos/exercícios (por exemplo, só nos pacientes).

Exemplo:
    python scripts/evaluate.py --run runs/cnn_keraal --manifest manifest.csv --root D:/KeraalDataset --groups 1A
"""
import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

from keraal.config import EXERCISES
from keraal.dataset import class_balance, load_recordings
from keraal.evaluation import evaluate_net, evaluate_reference
from keraal.manifest import read_manifest
from keraal.reference import ReferenceModel
from keraal.training import _clean, load_checkpoint, pick_device

from train import print_result  # reaproveita a formatação


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--manifest", default="manifest.csv")
    ap.add_argument("--root", required=True)
    ap.add_argument("--groups", default="", help="ex.: 1A,2A (vazio = todos os grupos rotulados)")
    ap.add_argument("--exercises", default=",".join(EXERCISES))
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    device = pick_device(a.device)
    run = Path(a.run)
    model, meta = load_checkpoint(run / "model.pt", device)
    groups = {g.strip().upper() for g in a.groups.split(",") if g.strip()}
    rows = [r for r in read_manifest(a.manifest) if not groups or r["group"] in groups]
    recs = load_recordings(rows, a.root, cache_dir=run.parent / "_cache",
                           exercises=[e.strip().upper() for e in a.exercises.split(",")])
    n, pos = class_balance(recs)
    print(f"{n} gravações ({pos} incorretas) | grupos: {sorted(groups) or 'todos'}")
    if n == 0:
        raise SystemExit("Nenhuma gravação rotulada nesses grupos.")
    net = evaluate_net(model, recs, meta["mean"], meta["std"], meta["thr_inc"], window=meta["window"], device=device)
    res = {"model": meta["model"], "thr_inc": meta["thr_inc"], "n_recordings": {"train": 0, "val": 0, "test": n},
           "net": {k: v for k, v in net.items() if k != "pred"}}
    if (run / "reference.pkl").exists():
        res["reference_dtw"] = evaluate_reference(ReferenceModel.load(run / "reference.pkl"), recs, window=meta["window"])
    print_result(res)
    tag = "_".join(sorted(groups)) or "todos"
    with open(run / f"eval_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(_clean(res), f, indent=2, ensure_ascii=False)
    print(f"\nSalvo em {run / f'eval_{tag}.json'}")


if __name__ == "__main__":
    main()
