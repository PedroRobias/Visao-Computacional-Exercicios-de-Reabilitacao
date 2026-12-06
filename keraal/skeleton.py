"""Leitura dos arquivos de keypoints BlazePose do KERAAL (JSON)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# Ordem oficial dos 33 pontos do BlazePose (a mesma do MediaPipe Pose).
BLAZE_NAMES = [
    "Nose", "Left_eye_inner", "Left_eye", "Left_eye_outer",
    "Right_eye_inner", "Right_eye", "Right_eye_outer", "Left_ear", "Right_ear",
    "Mouth_left", "Mouth_right", "Left_shoulder", "Right_shoulder",
    "Left_elbow", "Right_elbow", "Left_wrist", "Right_wrist",
    "Left_pinky", "Right_pinky", "Left_index", "Right_index",
    "Left_thumb", "Right_thumb", "Left_hip", "Right_hip",
    "Left_knee", "Right_knee", "Left_ankle", "Right_ankle",
    "Left_heel", "Right_heel", "Left_foot_index", "Right_foot_index",
]


def interpolate_nans(arr: np.ndarray) -> np.ndarray:
    """Preenche NaN por interpolação linear no tempo (eixo 0). Colunas só com NaN viram 0."""
    out = arr.copy()
    t = np.arange(out.shape[0])
    flat = out.reshape(out.shape[0], -1)
    for c in range(flat.shape[1]):
        col = flat[:, c]
        bad = np.isnan(col)
        if bad.all():
            flat[:, c] = 0.0
        elif bad.any():
            flat[bad, c] = np.interp(t[bad], t[~bad], col[~bad])
    return flat.reshape(out.shape)


def load_blazepose_json(path: str | Path) -> np.ndarray:
    """Lê um JSON de BlazePose do KERAAL e devolve um array (T, 33, 3) com x, y, z.

    Formato esperado: {"positions": {"1.0": {"Nose": [x, y, z], ...}, "2.0": {...}}}
    x e y são normalizados pela largura/altura do vídeo.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    pos = data.get("positions", data)
    keys = sorted(pos.keys(), key=float)
    if not keys:
        raise ValueError(f"Arquivo sem frames: {path}")
    nums = np.array([float(k) for k in keys])
    first = nums.min()
    n_frames = int(round(nums.max() - first)) + 1
    arr = np.full((n_frames, 33, 3), np.nan, dtype=np.float32)
    for k, n in zip(keys, nums):
        t = int(round(n - first))
        frame = pos[k]
        for j, name in enumerate(BLAZE_NAMES):
            v = frame.get(name)
            if v is None:
                continue
            vv = np.asarray(v, dtype=np.float32)
            arr[t, j, : min(3, vv.size)] = vv[:3]
    return interpolate_nans(arr)
