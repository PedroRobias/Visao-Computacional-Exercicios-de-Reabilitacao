"""Roda o YOLO-pose (Ultralytics) nos vídeos, só nos quadros das repetições anotadas, e salva um esqueleto COCO-17 por vídeo:
<out>/<video_id>_cam<c>_yolo.npy com forma (quadros do vídeo, 17, 3) = x/largura, y/altura, confiança (NaN onde não rodou).

  python scripts/rehab26_yolo_pose.py --root REHAB26_DATA --videos REHAB26_DATA/videos --out REHAB26_DATA/yolo_pose --model yolo11n-pose.pt --stride 2

Em CPU é lento (são milhares de quadros por vídeo); use GPU (--device 0) ou aumente --stride / use --limit. Escolhe a pessoa de maior
caixa e depois a mais próxima da posição anterior.
"""
import argparse
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from rehab26 import data as D  # noqa: E402
from rehab26_yolo import videos  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="yolo11n-pose.pt")
    ap.add_argument("--stride", type=int, default=2, help="processa 1 a cada N quadros (os demais são interpolados depois)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, help="processa só N vídeos/câmeras (teste)")
    ap.add_argument("--cams", type=int, nargs="+", default=[1, 2, 3])
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.model)
    root, out = Path(a.root), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows, _ = D.read_segmentation(next(root.glob("Segmentation*.csv")))
    vid_idx = videos.index_videos(a.videos)
    need = defaultdict(set)
    for r in rows:
        for f in range(max(0, r.first), r.last + 1, a.stride):
            for c in a.cams:
                need[(r.video_id, c)].add(f)
    for n, ((vid, cam), frames) in enumerate(sorted(need.items())):
        if a.limit and n >= a.limit:
            break
        dest = out / f"{vid}_cam{cam}_yolo.npy"
        vp = vid_idx.get((vid, cam))
        if vp is None or dest.exists():
            print(f"  {'sem vídeo' if vp is None else 'já existe'}: {vid} cam{cam}"); continue
        total, W, H = videos.video_info(vp)
        arr = np.full((total, 17, 3), np.nan, np.float32); prev = None
        for i, img in videos.read_frames(vp, frames):
            res = model.predict(img, imgsz=a.imgsz, verbose=False, device=a.device)[0]
            if res.keypoints is None or len(res.boxes) == 0:
                continue
            kp, bx = res.keypoints.data.cpu().numpy(), res.boxes.xyxy.cpu().numpy()
            area = (bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1])
            if prev is None:
                j = int(area.argmax())
            else:
                cen = np.stack([(bx[:, 0] + bx[:, 2]) / 2, (bx[:, 1] + bx[:, 3]) / 2], 1)
                j = int(np.linalg.norm(cen - prev, axis=1).argmin())
            prev = np.array([(bx[j, 0] + bx[j, 2]) / 2, (bx[j, 1] + bx[j, 3]) / 2])
            k = kp[j].copy(); k[:, 0] /= W; k[:, 1] /= H
            arr[i] = k
        np.save(dest, arr)
        print(f"  {vid} cam{cam}: {len(frames)} quadros -> {dest.name}", flush=True)


if __name__ == "__main__":
    main()
