"""Gera tabelas de características para a avaliação (rehab26_yolo_eval.py).

  --kind coco-mediapipe  17 pontos COCO tirados dos esqueletos MediaPipe (controle; já dá para rodar)
  --kind peak-mediapipe  as 59 características do quadro de pico (esqueleto MediaPipe; controle do modo "foto")
  --kind coco-yolo       17 pontos do YOLO-pose (saída de rehab26_yolo_pose.py)
  --kind yolo-embed      embeddings do YOLO de classificação sobre o recorte do quadro de pico (rehab26_yolo_embed.py)

Exemplos:
  python scripts/rehab26_yolo_tables.py --kind coco-mediapipe --root REHAB26_DATA --aspect 0.5625 --out runs/yolo/t_coco_mp.npz
  python scripts/rehab26_yolo_tables.py --kind coco-yolo --root REHAB26_DATA --yolo-dir REHAB26_DATA/yolo_pose --aspect 0.5625 --out runs/yolo/t_coco_yolo.npz
  python scripts/rehab26_yolo_tables.py --kind yolo-embed --root REHAB26_DATA --emb runs/yolo/emb.npz --out runs/yolo/t_embed.npz
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from keraal.skeleton import interpolate_nans  # noqa: E402
from rehab26 import data as D  # noqa: E402
from rehab26.config import CAM_OFFSET, MIN_REP_FRAMES  # noqa: E402
from rehab26.features import normalize_rep, peak_frame, pose_features, select_joints  # noqa: E402
from rehab26_yolo import coco, table  # noqa: E402


def find(root, pat):
    return next(Path(root).glob(pat))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["coco-mediapipe", "peak-mediapipe", "coco-yolo", "yolo-embed"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--aspect", type=float, default=0.5625)
    ap.add_argument("--yolo-dir")
    ap.add_argument("--emb")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cams", type=int, nargs="+", default=[1, 2, 3])
    a = ap.parse_args()
    root = Path(a.root)
    rows, _ = D.read_segmentation(find(root, "Segmentation*.csv"))
    X, keep, miss = [], [], 0
    if a.kind == "yolo-embed":
        z = np.load(a.emb, allow_pickle=False)
        emb = {str(k): v for k, v in zip(z["key"], z["emb"])}
        for r in rows:
            for c in a.cams:
                k = table.key_of(r.video_id, c, r.orientation, r.rep)
                if k in emb:
                    X.append(emb[k]); keep.append((r, c))
                else:
                    miss += 1
    else:
        idx = D.index_skeletons(root) if a.kind != "coco-yolo" else None
        cache = {}
        for r in rows:
            for c in a.cams:
                try:
                    if a.kind == "coco-yolo":
                        path = Path(a.yolo_dir) / f"{r.video_id}_cam{c}_yolo.npy"
                        if not path.exists():
                            miss += 1; continue
                        if path not in cache:
                            sk = np.load(path, allow_pickle=False)[..., :2].astype(np.float64)
                            sk[..., 0] *= a.aspect
                            cache = {path: sk}
                        sk17 = cache[path][r.first: r.last + 1]
                        if np.isnan(sk17).all() or len(sk17) < MIN_REP_FRAMES:
                            miss += 1; continue
                        sk17 = interpolate_nans(sk17)
                        F = coco.features17(coco.normalize17(sk17)); x = coco.flat_seq(F)
                    else:
                        fn = f"{r.video_id}_cam{c}_2d.npy"
                        if fn not in idx:
                            miss += 1; continue
                        if fn not in cache:
                            cache = {fn: D.load_skeleton(idx[fn], a.aspect)[0]}
                        sk = cache[fn]
                        lo, hi = max(0, r.first), min(len(sk) - 1, r.last)
                        if hi - lo + 1 < MIN_REP_FRAMES:
                            miss += 1; continue
                        if a.kind == "coco-mediapipe":
                            F = coco.features17(coco.normalize17(sk[lo: hi + 1][:, coco.MP_TO_COCO]))
                            x = coco.flat_seq(F)
                        else:  # peak-mediapipe
                            sk33 = np.zeros((len(sk), 33, 3), np.float32); sk33[..., :2] = sk
                            xy = normalize_rep(select_joints(sk33[lo: hi + 1]))
                            x = pose_features(xy[peak_frame(xy)][None])[0]
                except Exception as e:  # noqa: BLE001
                    warnings.warn(f"{r.video_id} cam{c} rep{r.rep}: {e}"); miss += 1; continue
                X.append(x); keep.append((r, c))
    table.save(a.out, np.stack(X), keep, note=a.kind)
    print(f"{len(X)} amostras salvas em {a.out} | sem dados: {miss} | dimensão {np.stack(X).shape[1]}")


if __name__ == "__main__":
    main()
