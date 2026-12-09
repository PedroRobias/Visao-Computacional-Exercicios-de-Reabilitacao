"""Tabela de características por (repetição, câmera): um vetor `x` por amostra + metadados.
Todos os experimentos (esqueleto MediaPipe, YOLO-pose, embeddings do YOLO) viram a mesma tabela e usam a
mesma avaliação (`scripts/rehab26_yolo_eval.py`)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

CAM_OFFSET = {1: 0, 2: 45, 3: 90}


def key_of(video_id, cam, orientation, rep):
    return f"{video_id}|cam{cam}|{orientation}|{rep}"


def meta_arrays(rows_cams):
    """rows_cams: lista de (RepRow, cam). Devolve dict de arrays de metadados na mesma ordem."""
    return {
        "key": np.array([key_of(r.video_id, c, r.orientation, r.rep) for r, c in rows_cams]),
        "person": np.array([r.person for r, c in rows_cams]),
        "exercise": np.array([r.exercise for r, c in rows_cams]),
        "cam": np.array([c for r, c in rows_cams]),
        "orientation": np.array([r.orientation for r, c in rows_cams]),
        "view": np.array([CAM_OFFSET[c] - r.orientation for r, c in rows_cams]),
        "rep": np.array([r.rep for r, c in rows_cams]),
        "inc": np.array([r.inc for r, c in rows_cams]),
        "label": np.array(["CORRECT" if r.inc == 0 else (r.intended or "ERR_UNKNOWN") for r, c in rows_cams]),
    }


def save(path, x, rows_cams, note=""):
    m = meta_arrays(rows_cams)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, x=np.asarray(x, np.float32), note=np.array(note), **m)


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}
