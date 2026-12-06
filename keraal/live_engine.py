"""Motor de feedback ao vivo: recebe keypoints frame a frame e devolve nota/alertas.

Não depende de câmera nem de MediaPipe: recebe os 33 landmarks de cada frame. Por isso dá para
testá-lo reproduzindo um JSON do KERAAL (scripts/live.py --replay) sem webcam.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .config import BODY_PARTS, BODY_PARTS_PT, EXERCISES
from .dataset import window_tensor
from .features import FEATURE_NAMES, apply_aspect, pose_features, select_joints

# Atividade = quanto cotovelos, punhos e nariz se mexem na janela (em unidades de tronco).
_ACT_IDX = [FEATURE_NAMES.index(f"{j}_{c}") for j in ("l_elbow", "r_elbow", "l_wrist", "r_wrist", "nose") for c in "xy"]
from .reference import ReferenceModel
from .training import load_checkpoint


@dataclass
class Feedback:
    ready: bool = False
    p_inc: float = 0.0
    alert: bool = False
    parts_net: list = field(default_factory=list)
    bp_prob: dict = field(default_factory=dict)
    ratios: dict = field(default_factory=dict)
    ref_alert: bool = False
    parts_ref: list = field(default_factory=list)
    idle: bool = False
    activity: float = 0.0
    latency_ms: float = 0.0
    message: str = "Aquecendo: preenchendo a janela de movimento..."


class LiveCoach:
    def __init__(self, run_dir, exercise="CTK", hop=6, smooth=0.6, patience=2, device="cpu",
                 use_reference=True, thr_inc=None, min_vis=0.4, max_missing=15, idle_thr=0.04):
        """run_dir: pasta de um treino (um modelo para todos os exercícios) OU um dict
        {"CTK": pasta, "ELK": pasta, ...} com um modelo por exercício, carregado quando o exercício é escolhido."""
        self.run_map = run_dir if isinstance(run_dir, dict) else None
        self.run_dir = None if self.run_map else Path(run_dir)
        self.device, self.use_reference, self.thr_override = device, use_reference, thr_inc
        self.hop, self.smooth, self.patience = hop, smooth, patience
        self.min_vis, self.max_missing, self.idle_thr = min_vis, max_missing, idle_thr
        self.buf: deque = deque()
        self.exercise = None
        self.set_exercise(exercise)

    def _load(self, run):
        run = Path(run)
        if not (run / "model.pt").exists():
            raise FileNotFoundError(f"Não achei {run / 'model.pt'}. Treine esse exercício antes (scripts/train.py).")
        self.model, self.meta = load_checkpoint(run / "model.pt", self.device)
        self.window = self.meta["window"]
        self.thr_inc = float(self.thr_override) if self.thr_override is not None else self.meta["thr_inc"]
        self.thr_bp = self.meta["thr_bp"]
        self.ref = ReferenceModel.load(run / "reference.pkl") if self.use_reference and (run / "reference.pkl").exists() else None
        self.buf = deque(maxlen=self.window)

    # ----------------------------------------------------------------- estado
    def reset(self):
        self.buf.clear()
        self.n = 0
        self.missing = 0
        self.p_ema = None
        self.bp_ema = None
        self.ratio_ema = {}
        self.streak = 0
        self.ref_streak = 0
        self.last = Feedback()

    def set_exercise(self, exercise: str):
        if exercise not in EXERCISES:
            raise ValueError(f"Exercício desconhecido: {exercise}")
        if self.run_map is not None:
            if exercise not in self.run_map:
                raise ValueError(f"Sem modelo para {exercise}")
            self._load(self.run_map[exercise])       # carrega o modelo SÓ depois de escolher o exercício
        elif self.exercise is None:
            self._load(self.run_dir)
        self.exercise = exercise
        self.reset()
        self.act_ema = None

    # ----------------------------------------------------------------- entrada
    def push(self, landmarks, aspect: float, visibility: float = 1.0):
        """Adiciona um frame. Devolve Feedback quando houve nova inferência, senão None."""
        if landmarks is None or visibility < self.min_vis:
            self.missing += 1
            if self.missing > self.max_missing:       # perdeu a pessoa por tempo demais
                self.reset()
                self.last = Feedback(message="Pessoa nao detectada: fique inteira no quadro.")
                return self.last
            if not self.buf:
                return None
            self.buf.append(self.buf[-1])             # lacuna curta: repete a última pose
        else:
            self.missing = 0
            xy = apply_aspect(select_joints(np.asarray(landmarks)[None]), aspect)[0]
            self.buf.append(xy)
        self.n += 1
        if len(self.buf) == self.window and self.n % self.hop == 0:
            self.last = self._infer()
            return self.last
        return None

    # ----------------------------------------------------------------- inferência
    def _infer(self) -> Feedback:
        t0 = time.perf_counter()
        xy = np.stack(self.buf)
        feats = pose_features(xy)
        act = float(np.mean(feats[:, _ACT_IDX].std(0)))
        self.act_ema = act if self.act_ema is None else 0.5 * self.act_ema + 0.5 * act
        if self.act_ema < self.idle_thr:        # pessoa parada: o modelo não foi treinado para isso, então não opina
            self.streak = self.ref_streak = 0
            return Feedback(ready=True, idle=True, activity=self.act_ema, latency_ms=(time.perf_counter() - t0) * 1000.0,
                            message="Sem movimento: faca o exercicio")
        x = window_tensor(xy, self.exercise, self.meta["mean"], self.meta["std"])
        with torch.no_grad():
            inc, bp = self.model(torch.from_numpy(x)[None].to(self.device))
        p = float(torch.sigmoid(inc)[0])
        pb = torch.sigmoid(bp)[0].cpu().numpy()
        a = self.smooth
        self.p_ema = p if self.p_ema is None else a * self.p_ema + (1 - a) * p
        self.bp_ema = pb if self.bp_ema is None else a * self.bp_ema + (1 - a) * pb
        self.streak = self.streak + 1 if self.p_ema >= self.thr_inc else 0
        alert = self.streak >= self.patience
        parts_net = [BODY_PARTS[k] for k in range(3) if self.bp_ema[k] >= self.thr_bp] if alert else []

        ratios, parts_ref, ref_alert = {}, [], False
        if self.ref is not None and self.ref.has(self.exercise):
            raw = self.ref.score(self.exercise, feats)
            for k, v in raw.items():
                if np.isfinite(v):
                    self.ratio_ema[k] = v if k not in self.ratio_ema else a * self.ratio_ema[k] + (1 - a) * v
                ratios[k] = self.ratio_ema.get(k, float("nan"))
            parts_ref = [k for k, v in ratios.items() if np.isfinite(v) and v > 1.0]
            self.ref_streak = self.ref_streak + 1 if parts_ref else 0
            ref_alert = self.ref_streak >= self.patience
            if not ref_alert:
                parts_ref = []

        if alert:
            names = parts_net or parts_ref
            msg = "Atencao: verifique " + ", ".join(BODY_PARTS_PT[k] for k in names) if names else "Atencao: execucao fora do padrao"
        elif ref_alert:
            msg = "Referencia: desvio em " + ", ".join(BODY_PARTS_PT[k] for k in parts_ref)
        else:
            msg = "Execucao OK"
        return Feedback(
            ready=True, p_inc=float(self.p_ema), alert=alert, parts_net=parts_net,
            bp_prob={k: float(self.bp_ema[i]) for i, k in enumerate(BODY_PARTS)},
            ratios=ratios, ref_alert=ref_alert, parts_ref=parts_ref, activity=self.act_ema,
            latency_ms=(time.perf_counter() - t0) * 1000.0, message=msg)
