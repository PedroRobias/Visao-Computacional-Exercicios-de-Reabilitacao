"""Leitura do REHAB26-ViewAngles, amostras por repetição e câmera, e Dataset do PyTorch."""
from __future__ import annotations

import csv
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
try:
    import torch
    from torch.utils.data import Dataset
except ImportError:  # recorte de vídeo não precisa de torch
    torch = None
    Dataset = object

from keraal.dataset import cut_window
from keraal.skeleton import interpolate_nans

from .config import (CAM_OFFSET, CAMERAS, CORRECT_SCORE, EXERCISE_IDS, EXERCISES, INCORRECT_SCORE,
                     MIN_REP_FRAMES, SEQ_LEN)
from .features import N_FEATURES, normalize_rep, peak_frame, pose_features, select_joints

IN_CHANNELS = N_FEATURES + len(EXERCISES)


# ---------------------------------------------------------------- CSV

def _read_csv(path: Path) -> list[dict]:
    text = Path(path).read_text(encoding="utf-8-sig")
    first = text.splitlines()[0] if text else ""
    delim = ";" if first.count(";") >= first.count(",") else ","
    rows = list(csv.DictReader(text.splitlines(), delimiter=delim))
    return [{(k or "").strip().lower(): (v or "").strip() for k, v in r.items()} for r in rows]


def _codes(*cells: str) -> list[str]:
    out = []
    for c in cells:
        for t in str(c or "").replace(";", ",").split(","):
            t = t.strip()
            if t and t.lower() not in ("nan", "none", "null"):
                out.append(t)
    return out


@dataclass
class RepRow:
    video_id: str
    exercise: str            # ABD | SQT | EXT
    person: str
    rep: int
    first: int
    last: int
    orientation: int
    inc: int                 # 0 correta, 1 incorreta
    errors: list             # códigos (str): o pretendido primeiro, depois os adicionais
    intended: str            # código do erro pretendido ('' se correta)

    @property
    def rep_key(self) -> str:
        return f"{self.video_id}|{self.orientation}|{self.rep}"


def read_segmentation(path) -> tuple[list[RepRow], dict]:
    """Lê o Segmentation.csv. Devolve (linhas, avisos)."""
    raw = _read_csv(Path(path))
    rows, skipped = [], {"exercicio_desconhecido": 0, "nota_invalida": 0, "quadros_invalidos": 0}
    for r in raw:
        try:
            ex_id = int(float(r["exercise_id"]))
        except (KeyError, ValueError):
            skipped["exercicio_desconhecido"] += 1
            continue
        if ex_id not in EXERCISE_IDS:
            skipped["exercicio_desconhecido"] += 1
            continue
        try:
            score = int(float(r["correctness_score"]))
        except (KeyError, ValueError):
            skipped["nota_invalida"] += 1
            continue
        if score == CORRECT_SCORE:
            inc = 0
        elif score == INCORRECT_SCORE:
            inc = 1
        else:
            skipped["nota_invalida"] += 1
            continue
        try:
            first, last = int(float(r["first_frame"])), int(float(r["last_frame"]))
            orient = int(float(r.get("person_orientation", "0") or 0))
            rep = int(float(r.get("repetition_number", "0") or 0))
        except (KeyError, ValueError):
            skipped["quadros_invalidos"] += 1
            continue
        if last - first + 1 < MIN_REP_FRAMES:
            skipped["quadros_invalidos"] += 1
            continue
        intended = _codes(r.get("error_description", ""))
        errs = _codes(r.get("error_description", ""), r.get("additional_errors", "")) if inc else []
        rows.append(RepRow(r["video_id"], EXERCISE_IDS[ex_id], r.get("person", "") or r["video_id"], rep,
                           first, last, orient, inc, errs, intended[0] if intended else ""))
    return rows, skipped


def build_error_vocab(rows: list[RepRow], error_types_csv=None) -> tuple[list[str], dict]:
    """Vocabulário de erros como 'EX:código' (um por exercício). Devolve (lista, nomes legíveis)."""
    keys = sorted({f"{r.exercise}:{c}" for r in rows for c in r.errors})
    names = {}
    if error_types_csv and Path(error_types_csv).exists():
        for r in _read_csv(Path(error_types_csv)):
            try:
                ex = EXERCISE_IDS[int(float(r["exercise_id"]))]
            except (KeyError, ValueError):
                continue
            code = r.get("error_code", "")
            if code:
                names[f"{ex}:{code}"] = r.get("error_description", "")
                if f"{ex}:{code}" not in keys:
                    keys.append(f"{ex}:{code}")
    return sorted(keys), names


# ---------------------------------------------------------------- esqueletos

def index_skeletons(root) -> dict[str, Path]:
    """Mapa nome-do-arquivo -> caminho, para todos os .npy sob a raiz (independe das subpastas)."""
    return {p.name: p for p in Path(root).rglob("*.npy")}


def _as_joints(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 2 and arr.shape[1] % 33 == 0:       # (T, 33*k) achatado
        arr = arr.reshape(arr.shape[0], 33, -1)
    if arr.ndim != 3 or arr.shape[1] != 33 or arr.shape[2] < 2:
        raise ValueError(f"formato inesperado {arr.shape}; esperado (frames, 33, >=2)")
    return arr.astype(np.float32)


def load_skeleton(path, aspect: float = 1.0) -> tuple[np.ndarray, bool]:
    """Lê um .npy e devolve ((T, 33, 2) em unidades isotrópicas, eram_normalizadas?).

    Coordenadas em [0, ~1.5] são tratadas como normalizadas e o x é multiplicado por `aspect`
    (largura/altura do vídeo). Valores maiores são tomados como pixels (aspect = 1). Para
    coordenadas 3D "world" (metros), o aspecto não importa: use --source 3d."""
    a = _as_joints(np.load(path, allow_pickle=False))[..., :2]
    a = interpolate_nans(np.where(np.isfinite(a), a, np.nan))
    normalized = bool(np.nanmax(np.abs(a)) <= 5.0)  # normalizado pode passar de 1 (pontos fora do quadro)
    if normalized and aspect != 1.0:
        a = a.copy()
        a[..., 0] *= aspect
    return a, normalized


# ---------------------------------------------------------------- amostras

@dataclass
class Sample:
    id: str
    rep_key: str
    exercise: str
    person: str
    cam: int
    view_angle: int
    orientation: int
    xy: np.ndarray                       # (T, 19, 2), normalizado pelo tronco
    inc: int
    err: np.ndarray                      # (n_err,) 0/1
    err_mask: np.ndarray                 # (n_err,) 1 nos códigos do próprio exercício
    intended: int = -1                   # índice do erro pretendido no vocabulário (-1 = correta)
    extra: dict = field(default_factory=dict)


def build_samples(root, rows: list[RepRow], vocab: list[str], source="2d", cams=CAMERAS,
                  aspect=1.0, max_view_angle=None, exercises=None, persons=None, verbose=True):
    """Cria uma Sample por (repetição, câmera). Pula o que não encontrar, com contagem no aviso."""
    root = Path(root)
    idx = index_skeletons(root)
    if not idx:
        raise FileNotFoundError(f"Nenhum .npy encontrado sob {root}. Extraia jointSequences-mediapipe.zip aí.")
    v_index = {k: i for i, k in enumerate(vocab)}
    own = {ex: np.array([1.0 if k.startswith(ex + ":") else 0.0 for k in vocab], np.float32) for ex in EXERCISES}

    by_file: dict[tuple, list[RepRow]] = {}
    for r in rows:
        if exercises and r.exercise not in exercises:
            continue
        if persons and r.person not in persons:
            continue
        for c in cams:
            by_file.setdefault((r.video_id, c), []).append(r)

    aspect = aspect if source == "2d" else 1.0           # coordenadas 3D "world" já são métricas
    samples, missing, bad, filtered, ranges = [], 0, 0, 0, {"faixa<=1.5": 0, "faixa>1.5": 0}
    for (vid, cam), reps in by_file.items():
        fn = f"{vid}_cam{cam}_{source}.npy"
        if fn not in idx:
            missing += len(reps)
            continue
        try:
            sk, normed = load_skeleton(idx[fn], aspect)
        except Exception as e:
            warnings.warn(f"Ignorando {fn}: {e}")
            bad += len(reps)
            continue
        ranges["faixa<=1.5" if normed else "faixa>1.5"] += 1
        sk33 = np.zeros((len(sk), 33, 3), np.float32)
        sk33[..., :2] = sk
        for r in reps:
            view = CAM_OFFSET[cam] - r.orientation
            if max_view_angle is not None and abs(view) > max_view_angle:
                filtered += 1
                continue
            a, b = max(0, r.first), min(len(sk) - 1, r.last)
            if b - a + 1 < MIN_REP_FRAMES:
                bad += 1
                continue
            xy = normalize_rep(select_joints(sk33[a : b + 1]))
            err = np.zeros(len(vocab), np.float32)
            for c in r.errors:
                k = v_index.get(f"{r.exercise}:{c}")
                if k is not None:
                    err[k] = 1.0
            inten = v_index.get(f"{r.exercise}:{r.intended}", -1) if r.intended else -1
            samples.append(Sample(f"{vid}_cam{cam}_{r.orientation}_{r.rep}", r.rep_key, r.exercise, r.person, cam,
                                  view, r.orientation, xy, r.inc, err, own[r.exercise], inten))
    if verbose:
        print(f"  amostras: {len(samples)} | arquivos de esqueleto: {ranges} | sem arquivo: {missing} | "
              f"inválidas: {bad} | fora do filtro de vista: {filtered}")
        if ranges["faixa<=1.5"] and aspect == 1.0 and source == "2d":
            print("  AVISO: coordenadas 2D normalizadas com --aspect 1.0. Se o vídeo não é quadrado, informe "
                  "--aspect largura/altura (ex.: 0.5625 retrato 1080x1920, 1.778 paisagem) ou use --source 3d.")
    return samples


# ---------------------------------------------------------------- divisões

def person_folds(persons: list[str]) -> list[tuple[list[str], list[str], list[str]]]:
    """Deixa uma pessoa fora (teste) por vez; a seguinte, em ordem, é a validação; o resto treina."""
    persons = sorted(persons)
    n = len(persons)
    if n < 3:
        raise ValueError(f"São necessárias ao menos 3 pessoas (treino, validação, teste); há {n}.")
    folds = []
    for i in range(n):
        test = [persons[i]]
        val = [persons[(i + 1) % n]]
        train = [p for p in persons if p not in test + val]
        folds.append((train, val, test))
    return folds


def select(samples, persons):
    s = set(persons)
    return [x for x in samples if x.person in s]


# ---------------------------------------------------------------- Dataset

def resample_rep(xy: np.ndarray, length: int, start_jit=0, end_jit=0) -> np.ndarray:
    T = len(xy)
    a = int(np.clip(start_jit, 0, max(0, T - 2)))
    b = int(np.clip(T - 1 + end_jit, a + 1, T - 1))
    return cut_window(xy, a, b - a + 1, length)


def augment(xy: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Rotação pequena, escala horizontal e ruído, em unidades de tronco (já normalizado)."""
    th = rng.uniform(-0.06, 0.06)
    c, s = np.cos(th), np.sin(th)
    out = xy @ np.array([[c, -s], [s, c]], dtype=np.float32).T
    out[..., 0] *= rng.uniform(0.92, 1.08)
    out += rng.normal(0.0, 0.01, out.shape).astype(np.float32)
    return out.astype(np.float32)


def make_input(xy_rep: np.ndarray, exercise: str, mean, std, mode="seq", seq_len=SEQ_LEN) -> np.ndarray:
    """Repetição normalizada -> (canais, T).

    mode 'seq': `xy_rep` já vem reamostrada para seq_len quadros (T = seq_len).
    mode 'frame' ("foto"): usa só o quadro de pico do movimento (T = 1)."""
    if mode == "frame":
        f = (pose_features(xy_rep[peak_frame(xy_rep)][None]) - mean) / std
    else:
        f = (pose_features(xy_rep) - mean) / std
    ex = np.zeros((len(f), len(EXERCISES)), np.float32)
    ex[:, EXERCISES.index(exercise)] = 1.0
    return np.concatenate([f, ex], axis=1).T.astype(np.float32)


def _rep_features(s: Sample, mode, seq_len):
    if mode == "frame":
        return pose_features(s.xy[peak_frame(s.xy)][None])
    return pose_features(resample_rep(s.xy, seq_len))


def compute_norm(samples, mode="seq", seq_len=SEQ_LEN):
    f = np.concatenate([_rep_features(s, mode, seq_len) for s in samples], 0)
    return f.mean(0).astype(np.float32), np.maximum(f.std(0), 1e-3).astype(np.float32)


class RepDataset(Dataset):
    def __init__(self, samples, mean, std, mode="seq", seq_len=SEQ_LEN, train=False, seed=0):
        self.s, self.mean, self.std, self.mode, self.seq_len, self.train = samples, mean, std, mode, seq_len, train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.s)

    def __getitem__(self, i):
        s = self.s[i]
        xy = s.xy
        if self.train:
            T = len(xy)
            jit = max(1, int(0.05 * T))
            xy = resample_rep(xy, max(self.seq_len, 8), int(self.rng.integers(0, jit + 1)), -int(self.rng.integers(0, jit + 1)))
            xy = augment(xy, self.rng)
        if self.mode == "seq":
            xy = resample_rep(xy, self.seq_len)
        x = make_input(xy, s.exercise, self.mean, self.std, self.mode, self.seq_len)
        return (torch.from_numpy(x), torch.tensor(float(s.inc)), torch.from_numpy(s.err),
                torch.from_numpy(s.err_mask), torch.tensor(i))
