"""17 pontos no formato COCO (YOLO-pose) e características geométricas calculadas a partir deles.

Serve a dois usos: (1) esqueletos do YOLO-pose; (2) controle: os mesmos 17 pontos tirados do MediaPipe
(MP_TO_COCO), para separar o efeito do estimador de pose do efeito de ter menos pontos (sem pés/mãos)."""
from __future__ import annotations

import numpy as np

COCO = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_sho", "r_sho", "l_elb", "r_elb", "l_wri", "r_wri",
        "l_hip", "r_hip", "l_knee", "r_knee", "l_ank", "r_ank"]
MP_TO_COCO = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
I = {n: i for i, n in enumerate(COCO)}


def _ang(a, b, c):
    """Ângulo interno (graus) em b, entre ba e bc."""
    u, v = a - b, c - b
    cs = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cs, -1, 1)))


def _from_down(v):
    """Ângulo (graus) entre o vetor v e 'para baixo' (y cresce para baixo na imagem)."""
    return np.degrees(np.arctan2(np.abs(v[..., 0]), v[..., 1]))


def _signed_from_up(v):
    """Inclinação com sinal de v em relação à vertical para cima (+ = para a direita da imagem)."""
    return np.degrees(np.arctan2(v[..., 0], -v[..., 1]))


def _tilt(l, r):
    d = r - l
    return np.degrees(np.arctan2(d[..., 1], d[..., 0]))


def normalize17(xy: np.ndarray) -> np.ndarray:
    """(T,17,2) em unidades isotrópicas -> centrado no meio dos quadris e dividido pelo tronco (mediana)."""
    hipc = xy[:, [I["l_hip"], I["r_hip"]]].mean(1, keepdims=True)
    shc = xy[:, [I["l_sho"], I["r_sho"]]].mean(1)
    torso = np.median(np.linalg.norm(shc - hipc[:, 0], axis=-1))
    return (xy - hipc) / max(float(torso), 1e-6)


def features17(xy: np.ndarray) -> np.ndarray:
    """(T,17,2) normalizado por `normalize17` -> (T,F): posições (34) + ângulos e distâncias derivados."""
    p = lambda n: xy[:, I[n]]
    sh = (p("l_sho") + p("r_sho")) / 2
    hp = (p("l_hip") + p("r_hip")) / 2
    cols = [xy.reshape(len(xy), -1)]
    d = {
        "trunk_lean": _signed_from_up(sh - hp),
        "shoulder_tilt": _tilt(p("l_sho"), p("r_sho")),
        "hip_tilt": _tilt(p("l_hip"), p("r_hip")),
        "head_tilt": _tilt(p("l_ear"), p("r_ear")),
        "shoulder_width": np.linalg.norm(p("r_sho") - p("l_sho"), axis=-1),
    }
    for s in ("l", "r"):
        d[f"elbow_{s}"] = _ang(p(f"{s}_sho"), p(f"{s}_elb"), p(f"{s}_wri"))
        d[f"arm_elev_{s}"] = _from_down(p(f"{s}_elb") - p(f"{s}_sho"))
        d[f"arm_signed_{s}"] = _signed_from_up(p(f"{s}_elb") - p(f"{s}_sho"))
        d[f"knee_{s}"] = _ang(p(f"{s}_hip"), p(f"{s}_knee"), p(f"{s}_ank"))
        d[f"hip_{s}"] = _ang(p(f"{s}_sho"), p(f"{s}_hip"), p(f"{s}_knee"))
        d[f"shin_lean_{s}"] = _signed_from_up(p(f"{s}_knee") - p(f"{s}_ank"))
        d[f"knee_ank_dx_{s}"] = p(f"{s}_knee")[:, 0] - p(f"{s}_ank")[:, 0]
        d[f"wrist_sho_{s}"] = np.linalg.norm(p(f"{s}_wri") - p(f"{s}_sho"), axis=-1)
    cols.append(np.stack(list(d.values()), 1))
    return np.concatenate(cols, 1).astype(np.float32)


def flat_seq(F: np.ndarray, n: int = 16) -> np.ndarray:
    """(T,F) -> n pontos no tempo por canal + mínimo, máximo e média (mesmo esquema do baseline logístico)."""
    t = np.linspace(0, 1, len(F))
    g = np.linspace(0, 1, n)
    R = np.stack([np.interp(g, t, F[:, j]) for j in range(F.shape[1])], 1)
    return np.concatenate([R.reshape(-1), F.min(0), F.max(0), F.mean(0)]).astype(np.float32)
