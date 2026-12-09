"""Características por quadro para o REHAB26 (corpo inteiro: braços, tronco, pernas e pés).

Reaproveita os auxiliares de ângulo do pacote `keraal`. Fonte única: treino, avaliação e qualquer
uso futuro ao vivo devem chamar `pose_features`.
"""
from __future__ import annotations

import numpy as np

from keraal.features import _angle_from_up, _interior_angle

from .config import MP_SELECT

# Posições dentro do array reduzido (19 pontos), na ordem de MP_SELECT.
NOSE, LEAR, REAR, LSH, RSH, LEL, REL, LWR, RWR, LHIP, RHIP, LKN, RKN, LAN, RAN, LHEEL, RHEEL, LFOOT, RFOOT = range(19)

JOINT_NAMES = [
    "nose", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
    "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle", "l_heel", "r_heel", "l_foot", "r_foot",
]
DERIVED_NAMES = [
    "trunk_lean", "shoulder_tilt", "hip_tilt", "shoulder_width", "head_tilt",
    "l_elbow_angle", "r_elbow_angle", "l_arm_elev", "r_arm_elev",
    "l_knee_angle", "r_knee_angle", "l_hip_angle", "r_hip_angle",
    "l_shin_lean", "r_shin_lean", "l_knee_over_toe", "r_knee_over_toe",
    "l_heel_rise", "r_heel_rise", "knee_ankle_ratio", "wrist_dist",
]
FEATURE_NAMES = [f"{n}_{c}" for n in JOINT_NAMES for c in "xy"] + DERIVED_NAMES
N_POS = len(JOINT_NAMES) * 2
N_FEATURES = len(FEATURE_NAMES)


def select_joints(arr: np.ndarray) -> np.ndarray:
    """(T, 33, >=2) -> (T, 19, 2)."""
    return np.asarray(arr, dtype=np.float32)[:, MP_SELECT, :2].copy()


def normalize_rep(xy: np.ndarray) -> np.ndarray:
    """Divide pelo comprimento mediano do tronco da repetição (independe da distância à câmera).

    Mantém a origem; as características centralizam no quadril a cada quadro."""
    xy = np.asarray(xy, dtype=np.float32)
    hip = (xy[:, LHIP] + xy[:, RHIP]) / 2
    sh = (xy[:, LSH] + xy[:, RSH]) / 2
    scale = float(np.median(np.linalg.norm(sh - hip, axis=1)))
    if not np.isfinite(scale) or scale < 1e-6:
        scale = 1.0
    return (xy / scale).astype(np.float32)


def pose_features(xy: np.ndarray) -> np.ndarray:
    """(T, 19, 2), já normalizado por `normalize_rep` -> (T, N_FEATURES). Ângulos divididos por pi."""
    xy = np.asarray(xy, dtype=np.float32)
    hip_mid = (xy[:, LHIP] + xy[:, RHIP]) / 2
    sh_mid = (xy[:, LSH] + xy[:, RSH]) / 2
    p = xy - hip_mid[:, None, :]
    eps = 1e-6

    trunk = _angle_from_up(sh_mid - hip_mid) / np.pi
    sh_vec = xy[:, LSH] - xy[:, RSH]
    hip_vec = xy[:, LHIP] - xy[:, RHIP]
    ear_vec = xy[:, LEAR] - xy[:, REAR]
    sh_tilt = np.arctan2(sh_vec[:, 1], sh_vec[:, 0]) / np.pi
    hip_tilt = np.arctan2(hip_vec[:, 1], hip_vec[:, 0]) / np.pi
    head_tilt = np.arctan2(ear_vec[:, 1], ear_vec[:, 0]) / np.pi
    sh_width = np.linalg.norm(sh_vec, axis=1)

    down = np.zeros_like(sh_vec)
    down[:, 1] = 1.0
    ang = lambda a, b, c: _interior_angle(xy[:, a] - xy[:, b], xy[:, c] - xy[:, b]) / np.pi
    l_elbow, r_elbow = ang(LSH, LEL, LWR), ang(RSH, REL, RWR)
    l_elev = _interior_angle(xy[:, LEL] - xy[:, LSH], down) / np.pi
    r_elev = _interior_angle(xy[:, REL] - xy[:, RSH], down) / np.pi
    l_knee, r_knee = ang(LHIP, LKN, LAN), ang(RHIP, RKN, RAN)
    l_hipa, r_hipa = ang(LSH, LHIP, LKN), ang(RSH, RHIP, RKN)
    l_shin = _angle_from_up(xy[:, LKN] - xy[:, LAN]) / np.pi
    r_shin = _angle_from_up(xy[:, RKN] - xy[:, RAN]) / np.pi

    # joelho além da ponta do pé: positivo quando o joelho passa da ponta na direção em que o pé aponta
    l_dir = np.sign(xy[:, LFOOT, 0] - xy[:, LHEEL, 0])
    r_dir = np.sign(xy[:, RFOOT, 0] - xy[:, RHEEL, 0])
    l_kot = l_dir * (xy[:, LKN, 0] - xy[:, LFOOT, 0])
    r_kot = r_dir * (xy[:, RKN, 0] - xy[:, RFOOT, 0])
    # calcanhar levantado: o eixo y da imagem cresce para baixo, então calcanhar acima da ponta => positivo
    l_heel = xy[:, LFOOT, 1] - xy[:, LHEEL, 1]
    r_heel = xy[:, RFOOT, 1] - xy[:, RHEEL, 1]
    knee_d = np.linalg.norm(xy[:, LKN] - xy[:, RKN], axis=1)
    ank_d = np.linalg.norm(xy[:, LAN] - xy[:, RAN], axis=1)
    ratio = np.clip(knee_d / (ank_d + eps), 0.0, 5.0)
    wrist_d = np.linalg.norm(xy[:, LWR] - xy[:, RWR], axis=1)

    derived = np.stack(
        [trunk, sh_tilt, hip_tilt, sh_width, head_tilt, l_elbow, r_elbow, l_elev, r_elev,
         l_knee, r_knee, l_hipa, r_hipa, l_shin, r_shin, l_kot, r_kot, l_heel, r_heel, ratio, wrist_d],
        axis=1,
    )
    feats = np.concatenate([p.reshape(len(p), -1), derived], axis=1).astype(np.float32)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def peak_frame(xy: np.ndarray, n_ref: int = 5) -> int:
    """Quadro de maior afastamento da pose inicial: a "foto" do ponto máximo do movimento.

    Genérico (não depende do exercício): distância das posições centradas no quadril em relação à
    mediana dos primeiros `n_ref` quadros."""
    f = pose_features(xy)[:, :N_POS]
    ref = np.median(f[: max(1, min(n_ref, len(f)))], axis=0)
    return int(np.argmax(np.linalg.norm(f - ref, axis=1)))
