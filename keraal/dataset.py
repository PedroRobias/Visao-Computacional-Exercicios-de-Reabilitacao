"""Gravações, janelas deslizantes, divisão por participante e Dataset do PyTorch."""
from __future__ import annotations

import hashlib
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .annotations import bodypart_vector
from .config import EXERCISES, FPS, WINDOW
from .features import N_FEATURES, apply_aspect, pose_features, select_joints
from .skeleton import load_blazepose_json


@dataclass
class Recording:
    id: str
    group: str
    exercise: str
    subject: str
    xy: np.ndarray                      # (T, 13, 2), com a proporção da imagem já aplicada
    inc: int                            # 0 correta, 1 incorreta
    bp: list                            # [LeftArm, RightArm, Spine]; -1 = desconhecido
    spans: list = field(default_factory=list)   # [(ini_frame, fim_frame, bp_vec | None)]

    @property
    def subject_key(self) -> str:
        return f"{self.group}:{self.subject}" if self.subject else f"{self.group}:{self.id}"


def load_recordings(rows, root, cache_dir=None, only_labeled=True, exercises=None, min_frames=16):
    """Lê os JSONs listados no manifesto e devolve uma lista de Recording."""
    root = Path(root)
    cache = Path(cache_dir) if cache_dir else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    recs, skipped = [], 0
    for r in rows:
        if only_labeled and r["inc"] < 0:
            continue
        if exercises and r["exercise"] not in exercises:
            continue
        if r["exercise"] not in EXERCISES:
            skipped += 1
            continue
        key = hashlib.sha1(f"{r['path']}|{r['aspect']}".encode()).hexdigest()[:16]
        xy = None
        if cache and (cache / f"{key}.npy").exists():
            xy = np.load(cache / f"{key}.npy")
        if xy is None:
            try:
                arr = load_blazepose_json(root / r["path"])
            except Exception as e:
                warnings.warn(f"Ignorando {r['path']}: {e}")
                skipped += 1
                continue
            xy = apply_aspect(select_joints(arr), r["aspect"]).astype(np.float32)
            if cache:
                np.save(cache / f"{key}.npy", xy)
        if len(xy) < min_frames:
            skipped += 1
            continue
        spans = []
        for s in r.get("spans", []):
            spans.append((int(float(s["start"]) * FPS), int(float(s["end"]) * FPS), bodypart_vector(s.get("bodypart"))))
        recs.append(Recording(r["id"], r["group"], r["exercise"], r["subject"], xy, r["inc"], list(r["bp"]), spans))
    if skipped:
        warnings.warn(f"{skipped} gravações ignoradas (nome/exercício desconhecido, erro de leitura ou curtas demais).")
    return recs


# ---------------------------------------------------------------- janelas

def make_items(recs, window=WINDOW, stride=8):
    items = []
    for ri, r in enumerate(recs):
        T = len(r.xy)
        starts = list(range(0, max(1, T - window + 1), stride))
        if T > window and starts[-1] != T - window:
            starts.append(T - window)
        items += [(ri, s) for s in starts]
    return items


def window_label(rec: Recording, start: int, length: int, use_spans=True, min_overlap=0.25):
    """Rótulo de uma janela: (inc, [bp_esq, bp_dir, coluna]) com -1 onde desconhecido."""
    if rec.inc == 0:
        return 0, [0, 0, 0]
    if use_spans and rec.spans:
        end = start + length
        covered = np.zeros(length, bool)
        bps = []
        for s0, s1, bpv in rec.spans:
            a, b = max(s0, start), min(s1, end)
            if b > a:
                covered[a - start : b - start] = True
                if bpv is not None:
                    bps.append(bpv)
        if covered.mean() >= min_overlap:
            if bps:
                return 1, [int(max(v[k] for v in bps)) for k in range(3)]
            return 1, list(rec.bp)
        return 0, [0, 0, 0]
    return 1, list(rec.bp)


def cut_window(xy: np.ndarray, start: int, length: int, out_len: int) -> np.ndarray:
    """Recorta `length` frames a partir de `start` e reamostra para `out_len` (interpolação linear)."""
    T = len(xy)
    idx = np.clip(np.linspace(start, start + length - 1, out_len), 0, T - 1)
    i0 = np.floor(idx).astype(int)
    i1 = np.minimum(i0 + 1, T - 1)
    w = (idx - i0)[:, None, None].astype(np.float32)
    return xy[i0] * (1 - w) + xy[i1] * w


def augment(xy: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Aumento de dados leve: rotação pequena, escala em x e ruído nos keypoints."""
    th = rng.uniform(-0.05, 0.05)
    c, s = np.cos(th), np.sin(th)
    out = xy @ np.array([[c, -s], [s, c]], dtype=np.float32).T
    out[..., 0] *= rng.uniform(0.9, 1.1)
    out += rng.normal(0.0, 0.004, out.shape).astype(np.float32)
    return out


def compute_norm(recs, items, window=WINDOW):
    feats = []
    for ri, s in items:
        feats.append(pose_features(cut_window(recs[ri].xy, s, window, window)))
    f = np.concatenate(feats, 0)
    mean = f.mean(0)
    std = np.maximum(f.std(0), 1e-3)
    return mean.astype(np.float32), std.astype(np.float32)


def window_tensor(xy_window: np.ndarray, exercise: str, mean, std) -> np.ndarray:
    """(W, 13, 2) -> (F, W) pronto para o modelo. Usado no treino e ao vivo."""
    f = (pose_features(xy_window) - mean) / std
    ex = np.zeros((len(f), len(EXERCISES)), np.float32)
    ex[:, EXERCISES.index(exercise)] = 1.0
    return np.concatenate([f, ex], axis=1).T.astype(np.float32)


IN_CHANNELS = N_FEATURES + len(EXERCISES)


class KeraalWindows(Dataset):
    def __init__(self, recs, items, mean, std, window=WINDOW, train=False, seed=0,
                 use_spans=True, min_overlap=0.25, warp=(0.85, 1.15)):
        self.recs, self.items = recs, items
        self.mean, self.std, self.window = mean, std, window
        self.train, self.use_spans, self.min_overlap, self.warp = train, use_spans, min_overlap, warp
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ri, s = self.items[i]
        r = self.recs[ri]
        L = self.window
        if self.train:
            L = int(round(self.window * self.rng.uniform(*self.warp)))
            s = s + int(self.rng.integers(-4, 5))
            s = int(np.clip(s, 0, max(0, len(r.xy) - L)))
        xy = cut_window(r.xy, s, L, self.window)
        if self.train:
            xy = augment(xy, self.rng)
        x = window_tensor(xy, r.exercise, self.mean, self.std)
        inc, bp = window_label(r, s, L, self.use_spans, self.min_overlap)
        return (torch.from_numpy(x), torch.tensor(float(inc)),
                torch.tensor(bp, dtype=torch.float32), torch.tensor(ri))


# ---------------------------------------------------------------- divisões

def _split_subjects(subjects, val_frac, test_frac, rng):
    subjects = sorted(subjects)
    rng.shuffle(subjects)
    n = len(subjects)
    n_test = max(1, int(round(n * test_frac))) if test_frac > 0 else 0
    n_val = max(1, int(round(n * val_frac))) if val_frac > 0 else 0
    n_test = min(n_test, max(0, n - 1))                 # sempre sobra ao menos 1 para treino
    n_val = min(n_val, max(0, n - 1 - n_test))
    if n < 3:
        warnings.warn(f"Só {n} participante(s): a divisão treino/validação/teste fica muito pobre.")
    return set(subjects[:n_test]), set(subjects[n_test : n_test + n_val]), set(subjects[n_test + n_val :])


def split_by_subject(recs, val_frac=0.15, test_frac=0.2, seed=0, tries=300):
    """Divide por participante (mesma pessoa nunca aparece em dois conjuntos).

    Tenta sementes seguidas até que validação e teste tenham gravações corretas E incorretas
    e ao menos uma gravação de paciente/saudável anotado (grupos 1A/2A) — senão a métrica fica
    sem sentido. Se não achar, usa a divisão da semente original e avisa."""
    if any(not r.subject for r in recs):
        warnings.warn("Há gravações sem id de participante: o vazamento entre treino e teste é possível.")
    subjects = {r.subject_key for r in recs}
    pick_from = lambda S: [r for r in recs if r.subject_key in S]

    def ok(rs):
        return len({r.inc for r in rs}) == 2 and any(r.group in ("1A", "2A") for r in rs)

    first = None
    for k in range(tries):
        rng = np.random.default_rng(seed + 1000 * k)
        test_s, val_s, train_s = _split_subjects(subjects, val_frac, test_frac, rng)
        parts = (pick_from(train_s), pick_from(val_s), pick_from(test_s))
        first = first or parts
        if ok(parts[1]) and ok(parts[2]) and parts[0]:
            return parts
    warnings.warn("Não achei divisão em que validação e teste tenham as duas classes; usando a primeira.")
    return first


def split_keraal_protocol(recs, val_frac=0.2, seed=0):
    """Protocolo do artigo do KERAAL: treina com os erros simulados (grupo 3) e testa nos
    pacientes/adultos anotados por médicos (grupos 1A e 2A)."""
    g3 = [r for r in recs if r.group == "3"]
    test = [r for r in recs if r.group in ("1A", "2A")]
    rng = np.random.default_rng(seed)
    _, val_s, train_s = _split_subjects({r.subject_key for r in g3}, val_frac, 0.0, rng)
    train = [r for r in g3 if r.subject_key in train_s]
    val = [r for r in g3 if r.subject_key in val_s]
    return train, val, test


def class_balance(recs):
    n = len(recs)
    pos = sum(1 for r in recs if r.inc == 1)
    return n, pos
