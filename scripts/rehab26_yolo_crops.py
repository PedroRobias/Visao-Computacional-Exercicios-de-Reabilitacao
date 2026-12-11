"""Recorta, de cada repetição e câmera, o quadro de pico do movimento (escolhido pelo esqueleto MediaPipe) em volta
do corpo e salva como JPEG. Roda no computador que tem os vídeos; os recortes (alguns MB) podem ser enviados depois.

  python scripts/rehab26_yolo_crops.py --root REHAB26_DATA --videos REHAB26_DATA/videos --aspect 0.5625 --out REHAB26_DATA/crops

Arquivos: <out>/<video_id>_cam<c>_o<orientação>_r<rep>.jpg (224x224). Os vídeos do dataset mostram rostos:
não publique os recortes (licença CC BY-NC 4.0 e privacidade).
"""
import argparse
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

try:  # o recorte não usa torch; se não estiver instalado, entra um módulo de mentira só para os imports passarem
    import torch  # noqa: F401
except ImportError:
    import types
    _t = types.ModuleType("torch"); _u = types.ModuleType("torch.utils"); _d = types.ModuleType("torch.utils.data")
    _d.Dataset = object; _d.DataLoader = object; _u.data = _d; _t.utils = _u
    sys.modules.update({"torch": _t, "torch.utils": _u, "torch.utils.data": _d})

from rehab26 import data as D  # noqa: E402
from rehab26.config import MIN_REP_FRAMES, MP_SELECT  # noqa: E402
from rehab26.features import normalize_rep, peak_frame, select_joints  # noqa: E402
from rehab26_yolo import table, videos  # noqa: E402


def square_crop(img, cx, cy, side, size=224):
    h, w = img.shape[:2]
    half = int(round(side / 2)); x0, y0 = int(round(cx)) - half, int(round(cy)) - half
    pad = max(0, -x0, -y0, x0 + 2 * half - w, y0 + 2 * half - h)
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE); x0 += pad; y0 += pad
    c = img[y0: y0 + 2 * half, x0: x0 + 2 * half]
    return cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="pasta com Segmentation*.csv e jointSequences-mediapipe")
    ap.add_argument("--videos", required=True, help="pasta com os vídeos extraídos de videos.zip")
    ap.add_argument("--aspect", type=float, default=0.5625)
    ap.add_argument("--out", required=True)
    ap.add_argument("--margin", type=float, default=0.15)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--cams", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--limit", type=int, help="processa só N repetições (teste rápido)")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows, _ = D.read_segmentation(next(root.glob("Segmentation*.csv")))
    if a.limit:
        rows = rows[: a.limit]
    sk_idx, vid_idx = D.index_skeletons(root), videos.index_videos(a.videos)
    print(f"{len(vid_idx)} vídeos encontrados em {a.videos}")
    by = defaultdict(list)
    for r in rows:
        for c in a.cams:
            by[(r.video_id, c)].append(r)
    done = miss = 0; t0 = time.time(); total = len(by)
    for k, ((vid, cam), reps) in enumerate(by.items(), 1):
        vp, sp = vid_idx.get((vid, cam)), sk_idx.get(f"{vid}_cam{cam}_2d.npy")
        if vp is None or sp is None:
            miss += len(reps); print(f"  sem {'vídeo' if vp is None else 'esqueleto'}: {vid} cam{cam}"); continue
        todo = [r for r in reps if not (out / f"{vid}_cam{cam}_o{r.orientation}_r{r.rep}.jpg").exists()]
        if not todo:                                                # retomada: este vídeo já foi feito
            print(f"[{k}/{total}] {vid} cam{cam}: já pronto", flush=True); continue
        reps = todo
        n, W, H = videos.video_info(vp)
        sk, _ = D.load_skeleton(sp, a.aspect)                       # (T,33,2); x já multiplicado pelo aspecto
        if abs(n - len(sk)) > 2:
            print(f"  AVISO {vid} cam{cam}: vídeo tem {n} quadros e o esqueleto {len(sk)}; conferir o alinhamento")
        plan = {}
        for r in reps:
            lo, hi = max(0, r.first), min(len(sk) - 1, r.last)
            if hi - lo + 1 < MIN_REP_FRAMES:
                continue
            sk33 = np.zeros((len(sk), 33, 3), np.float32); sk33[..., :2] = sk
            xy = normalize_rep(select_joints(sk33[lo: hi + 1]))
            f = lo + peak_frame(xy)
            pts = sk[f][MP_SELECT]                                   # pontos do corpo no quadro de pico
            x, y = pts[:, 0] / a.aspect * W, pts[:, 1] * H
            pad = a.margin
            bw, bh = x.max() - x.min(), y.max() - y.min()
            plan.setdefault(f, []).append((r, (x.min() + x.max()) / 2, (y.min() + y.max()) / 2, max(bw, bh) * (1 + 2 * pad)))
        for f, img in videos.read_frames(vp, plan.keys()):
            for r, cx, cy, side in plan[f]:
                cv2.imwrite(str(out / f"{vid}_cam{cam}_o{r.orientation}_r{r.rep}.jpg"), square_crop(img, cx, cy, max(side, 32), a.size),
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
                done += 1
        el = time.time() - t0
        print(f"[{k}/{total}] {vid} cam{cam}: {len(reps)} recortes | {100 * k / total:.0f}% | {el / 60:.1f} min", flush=True)
    print(f"recortes salvos: {done} | sem vídeo/esqueleto: {miss} | em {out}")


if __name__ == "__main__":
    main()
