"""Confere os dados do REHAB26 antes de treinar: colunas do CSV, contagens, formato e faixa dos .npy.

    python scripts/rehab26_inspect.py --root REHAB26_DATA
"""
import _bootstrap  # noqa: F401
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from rehab26.data import _read_csv, build_error_vocab, index_skeletons, read_segmentation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="REHAB26_DATA")
    ap.add_argument("--csv")
    a = ap.parse_args()
    root = Path(a.root)
    csv_path = Path(a.csv) if a.csv else next(iter(sorted(root.rglob("Segmentation*.csv"))), None)
    if not csv_path:
        raise SystemExit(f"Segmentation.csv não encontrado sob {root}")
    raw = _read_csv(csv_path)
    print(f"{csv_path}: {len(raw)} linhas; colunas: {list(raw[0].keys()) if raw else '-'}")
    rows, skipped = read_segmentation(csv_path)
    print(f"utilizáveis: {len(rows)} | ignoradas: {skipped}")
    print("por exercício e correção:", dict(Counter((r.exercise, r.inc) for r in rows)))
    print("por pessoa:", dict(Counter(r.person for r in rows)))
    print("orientações:", sorted(Counter(r.orientation for r in rows).items()))
    et = next(iter(sorted(root.rglob("Error_types*.csv"))), None)
    vocab, names = build_error_vocab(rows, et)
    print(f"códigos de erro ({len(vocab)}):")
    cnt = Counter(f"{r.exercise}:{c}" for r in rows for c in r.errors)
    for k in vocab:
        print(f"   {k:<10} {cnt.get(k, 0):>4} repetições  {names.get(k, '')}")
    idx = index_skeletons(root)
    print(f"\n.npy encontrados: {len(idx)}")
    for suf in ("_2d.npy", "_3d.npy"):
        names_ = [n for n in idx if n.endswith(suf)]
        print(f"  {suf}: {len(names_)}")
        if names_:
            arr = np.load(idx[names_[0]], allow_pickle=False)
            fin = arr[np.isfinite(arr)]
            print(f"    exemplo {names_[0]}: forma {arr.shape}, dtype {arr.dtype}")
            for c in range(min(arr.shape[-1], 4)):
                v = arr[..., c][np.isfinite(arr[..., c])]
                print(f"      eixo {c}: min {v.min():.3f}  max {v.max():.3f}  média {v.mean():.3f}")
            if suf == "_2d.npy":
                if np.abs(arr[..., :2][np.isfinite(arr[..., :2])]).max() <= 5.0:
                    print("      -> x,y parecem NORMALIZADOS (0-1). Use --aspect largura/altura do vídeo "
                          "(retrato 1080x1920 = 0.5625; paisagem 1920x1080 = 1.778) ou --source 3d.")
                else:
                    print("      -> x,y parecem em PIXELS: --aspect 1.0 está correto.")
    missing = 0
    for r in rows:
        for c in (1, 2, 3):
            if f"{r.video_id}_cam{c}_2d.npy" not in idx:
                missing += 1
    print(f"\nesqueletos 2D esperados que não existem: {missing} de {3 * len(rows)} (por repetição/câmera)")


if __name__ == "__main__":
    main()
