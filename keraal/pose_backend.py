"""Estimador de pose (MediaPipe / BlazePose) para a webcam ou para vídeos.

Os keypoints do KERAAL foram extraídos com BlazePose e o MediaPipe Pose usa a mesma família de
modelo, com os mesmos 33 pontos. Isso reduz (mas não elimina) a diferença entre treino e webcam:
a versão do modelo e a câmera do seu notebook são diferentes das usadas no dataset.

Versões novas do MediaPipe (>= ~0.10.2x) não trazem mais a API antiga (mp.solutions) e exigem um
arquivo de modelo (.task). Rode:  python scripts/download_pose_model.py
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .features import BLAZE_SELECT

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models" / "pose_landmarker_full.task"


class PoseBackend:
    def __init__(self, model_path: str | Path | None = None, complexity: int = 1):
        import mediapipe as mp

        self.mp = mp
        self.legacy = hasattr(mp, "solutions") and hasattr(mp.solutions, "pose")
        self._last_ts = -1
        if self.legacy:
            self._pose = mp.solutions.pose.Pose(
                model_complexity=complexity, min_detection_confidence=0.5, min_tracking_confidence=0.5)
        else:
            path = Path(model_path) if model_path else DEFAULT_MODEL
            if not path.exists():
                raise FileNotFoundError(
                    f"Modelo de pose não encontrado em {path}.\n"
                    "Baixe com:  python scripts/download_pose_model.py\n"
                    "(ou passe --pose-model caminho/para/pose_landmarker_full.task)")
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            opts = vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(path)),
                running_mode=vision.RunningMode.VIDEO, num_poses=1,
                min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5,
                min_tracking_confidence=0.5)
            self._landmarker = vision.PoseLandmarker.create_from_options(opts)

    def process(self, bgr: np.ndarray, t_ms: float):
        """Devolve (landmarks (33, 3) normalizados ou None, visibilidade média dos pontos usados)."""
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if self.legacy:
            res = self._pose.process(rgb)
            lms = res.pose_landmarks.landmark if res.pose_landmarks else None
        else:
            ts = max(int(t_ms), self._last_ts + 1)   # o MediaPipe exige timestamps crescentes
            self._last_ts = ts
            img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
            res = self._landmarker.detect_for_video(img, ts)
            lms = res.pose_landmarks[0] if res.pose_landmarks else None
        if lms is None:
            return None, 0.0
        arr = np.array([[l.x, l.y, l.z] for l in lms], dtype=np.float32)
        vis = float(np.mean([lms[i].visibility for i in BLAZE_SELECT]))
        return arr, vis

    def close(self):
        try:
            (self._pose if self.legacy else self._landmarker).close()
        except Exception:
            pass
