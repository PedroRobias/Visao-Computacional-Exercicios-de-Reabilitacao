"""Embeddings dos recortes com um YOLO de classificação (Ultralytics), sem ajuste fino.

  python scripts/rehab26_yolo_embed.py --crops REHAB26_DATA/crops --model yolo11n-cls.pt --out runs/yolo/emb.npz

Depois: rehab26_yolo_tables.py --kind yolo-embed --emb runs/yolo/emb.npz. A chave de cada recorte é
<video_id>|cam<c>|<orientação>|<rep> (a mesma das outras tabelas).
"""
import argparse
import re
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True)
    ap.add_argument("--model", default="yolo11n-cls.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.model)
    files = sorted(Path(a.crops).glob("*.jpg"))
    keys, embs = [], []
    pat = re.compile(r"^(?P<vid>.+)_cam(?P<cam>\d)_o(?P<ori>-?\d+)_r(?P<rep>\d+)$")
    for i in range(0, len(files), a.batch):
        chunk = files[i: i + a.batch]
        out = model.embed([str(f) for f in chunk], imgsz=a.imgsz, verbose=False, device=a.device)
        for f, e in zip(chunk, out):
            m = pat.match(f.stem)
            keys.append(f"{m['vid']}|cam{m['cam']}|{m['ori']}|{m['rep']}"); embs.append(np.asarray(e.cpu() if hasattr(e, 'cpu') else e).reshape(-1))
        print(f"  {min(i + a.batch, len(files))}/{len(files)}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, key=np.array(keys), emb=np.stack(embs).astype(np.float32), model=np.array(a.model))
    print(f"embeddings {np.stack(embs).shape} salvos em {a.out}")


if __name__ == "__main__":
    main()
