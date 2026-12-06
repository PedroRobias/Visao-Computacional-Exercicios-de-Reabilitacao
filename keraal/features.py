"""Características por frame calculadas a partir dos keypoints.

Esta é a ÚNICA fonte de verdade das características: treino, avaliação e a webcam ao vivo
chamam as mesmas funções, para que o modelo veja a mesma coisa nos três casos.
"""
from __future__ import annotations

import numpy as np

# Índices BlazePose usados (33 pontos -> 13 pontos).
BLAZE_SELECT = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
JOINT_NAMES = [
    "nose", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
    "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle",
]
# Posições dentro do array reduzido (13 pontos).
NOSE, LSH, RSH, LEL, REL, LWR, RWR, LHIP, RHIP, LKN, RKN, LAN, RAN = range(13)

DERIVED_NAMES = [
    "trunk_lean", "shoulder_tilt", "hip_tilt", "shoulder_width",
    "l_elbow_angle", "r_elbow_angle", "l_arm_elev", "r_arm_elev",
    "wrist_dist", "l_wrist_nose", "r_wrist_nose",
]
FEATURE_NAMES = [f"{n}_{c}" for n in JOINT_NAMES for c in "xy"] + DERIVED_NAMES
N_FEATURES = len(FEATURE_NAMES)  # 26 + 11 = 37


def _fi(name: str) -> int:
    return FEATURE_NAMES.index(name)


def _pos(*joints: str) -> list[int]:
    return [_fi(f"{j}_{c}") for j in joints for c in "xy"]


# Quais características descrevem cada parte do corpo (usado pelo método de referência/DTW).
FEATURE_GROUPS = {
    "LeftArm": _pos("l_elbow", "l_wrist")
    + [_fi("l_elbow_angle"), _fi("l_arm_elev"), _fi("l_wrist_nose"), _fi("wrist_dist")],
    "RightArm": _pos("r_elbow", "r_wrist")
    + [_fi("r_elbow_angle"), _fi("r_arm_elev"), _fi("r_wrist_nose"), _fi("wrist_dist")],
    "Spine": _pos("nose", "l_shoulder", "r_shoulder", "l_hip", "r_hip")
    + [_fi("trunk_lean"), _fi("shoulder_tilt"), _fi("hip_tilt"), _fi("shoulder_width")],
}


def select_joints(xy33: np.ndarray) -> np.ndarray:
    """(T, 33, >=2) -> (T, 13, 2) só com x, y dos pontos usados."""
    return np.asarray(xy33, dtype=np.float32)[:, BLAZE_SELECT, :2].copy()


def apply_aspect(xy: np.ndarray, aspect: float) -> np.ndarray:
    """Corrige o x normalizado (0-1) para unidades isotrópicas: x * largura/altura."""
    out = xy.copy()
    out[..., 0] *= aspect
    return out


def _angle_from_up(v: np.ndarray) -> np.ndarray:
    """Ângulo (rad) entre o vetor e a vertical para cima; positivo = inclinado para a direita da imagem."""
    return np.arctan2(v[..., 0], -v[..., 1])


def _interior_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Ângulo (0..pi) entre dois vetores (T, 2)."""
    na = np.linalg.norm(a, axis=-1) + 1e-8
    nb = np.linalg.norm(b, axis=-1) + 1e-8
    cos = np.clip((a * b).sum(-1) / (na * nb), -1.0, 1.0)
    return np.arccos(cos)


def pose_features(xy: np.ndarray) -> np.ndarray:
    """(T, 13, 2) com aspecto já corrigido -> (T, N_FEATURES).

    Centraliza no meio do quadril e divide pelo comprimento mediano do tronco da janela, para
    não depender da distância até a câmera. Os ângulos são divididos por pi (ficam em ~[-1, 1]).
    """
    xy = np.asarray(xy, dtype=np.float32)
    hip_mid = (xy[:, LHIP] + xy[:, RHIP]) / 2
    sh_mid = (xy[:, LSH] + xy[:, RSH]) / 2
    torso = np.linalg.norm(sh_mid - hip_mid, axis=1)
    scale = float(np.median(torso))
    if not np.isfinite(scale) or scale < 1e-6:
        scale = 1.0
    p = (xy - hip_mid[:, None, :]) / scale

    trunk = _angle_from_up(sh_mid - hip_mid) / np.pi
    sh_vec = xy[:, LSH] - xy[:, RSH]
    hip_vec = xy[:, LHIP] - xy[:, RHIP]
    sh_tilt = np.arctan2(sh_vec[:, 1], sh_vec[:, 0]) / np.pi
    hip_tilt = np.arctan2(hip_vec[:, 1], hip_vec[:, 0]) / np.pi
    sh_width = np.linalg.norm(sh_vec, axis=1) / scale

    down = np.zeros_like(sh_vec)
    down[:, 1] = 1.0
    l_elbow = _interior_angle(xy[:, LSH] - xy[:, LEL], xy[:, LWR] - xy[:, LEL]) / np.pi
    r_elbow = _interior_angle(xy[:, RSH] - xy[:, REL], xy[:, RWR] - xy[:, REL]) / np.pi
    l_elev = _interior_angle(xy[:, LEL] - xy[:, LSH], down) / np.pi
    r_elev = _interior_angle(xy[:, REL] - xy[:, RSH], down) / np.pi
    wrist_dist = np.linalg.norm(xy[:, LWR] - xy[:, RWR], axis=1) / scale
    l_wn = np.linalg.norm(xy[:, LWR] - xy[:, NOSE], axis=1) / scale
    r_wn = np.linalg.norm(xy[:, RWR] - xy[:, NOSE], axis=1) / scale

    derived = np.stack(
        [trunk, sh_tilt, hip_tilt, sh_width, l_elbow, r_elbow, l_elev, r_elev, wrist_dist, l_wn, r_wn],
        axis=1,
    )
    feats = np.concatenate([p.reshape(len(p), -1), derived], axis=1).astype(np.float32)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
