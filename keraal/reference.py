"""Método de referência: compara o movimento com execuções CORRETAS do dataset usando DTW.

Ideia: para cada parte do corpo (braço esquerdo, braço direito, coluna) mede-se o quão longe a
janela atual está da execução correta mais parecida. Esse método NÃO usa rótulos de erro nem de
parte do corpo, só execuções corretas, então localiza o desvio mesmo onde o dataset tem pouca
anotação. É complementar à rede (que aprende com os rótulos).

razão = distância / limiar calibrado (percentil 95 das distâncias entre janelas corretas de
participantes diferentes). razão > 1 => desvio acima do que execuções corretas costumam ter.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from .config import BODY_PARTS, WINDOW
from .dataset import cut_window
from .features import FEATURE_GROUPS, pose_features


def dtw_batch(q: np.ndarray, R: np.ndarray, band: int) -> np.ndarray:
    """DTW (com faixa de Sakoe-Chiba) de uma consulta q (n, d) contra M referências R (M, n, d).

    Vetorizado sobre as referências. Devolve (M,) com distância média por passo.
    """
    M, n, _ = R.shape
    C = np.sqrt(((q[None, :, None, :] - R[:, None, :, :]) ** 2).sum(-1)).astype(np.float32)  # (M, n, n)
    D = np.full((M, n + 1, n + 1), 1e18, dtype=np.float32)
    D[:, 0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(max(1, i - band), min(n, i + band) + 1):
            D[:, i, j] = C[:, i - 1, j - 1] + np.minimum(
                np.minimum(D[:, i - 1, j], D[:, i, j - 1]), D[:, i - 1, j - 1]
            )
    return D[:, n, n] / (2.0 * n)


class ReferenceModel:
    def __init__(self, window: int = WINDOW, down: int = 2, band: int = 8,
                 max_refs: int = 60, quantile: float = 0.95, calib_samples: int = 150):
        self.window, self.down, self.band = window, down, band
        self.max_refs, self.quantile, self.calib_samples = max_refs, quantile, calib_samples
        self.data: dict = {}   # exercício -> {mean, std, refs{parte: (M, n, d)}, rec(M,), thr{parte}, med{parte}}

    # ------------------------------------------------------------ treino
    def fit(self, recs, stride: int = 8, seed: int = 0):
        rng = np.random.default_rng(seed)
        for ex in sorted({r.exercise for r in recs}):
            good = [(ri, r) for ri, r in enumerate(recs) if r.exercise == ex and r.inc == 0]
            if len({r.subject_key for _, r in good}) < 2:
                continue
            feats, rec_ids = [], []
            for ri, r in good:
                T = len(r.xy)
                for s in range(0, max(1, T - self.window + 1), stride):
                    feats.append(pose_features(cut_window(r.xy, s, self.window, self.window)))
                    rec_ids.append(r.subject_key)
            feats = np.stack(feats)                       # (N, W, F)
            flat = feats.reshape(-1, feats.shape[-1])
            mean, std = flat.mean(0), np.maximum(flat.std(0), 1e-3)
            sel = np.arange(len(feats))
            if len(sel) > self.max_refs:
                sel = np.sort(rng.choice(sel, self.max_refs, replace=False))
            rec_arr = np.array(rec_ids)[sel]
            refs = {}
            for part in BODY_PARTS:
                cols = FEATURE_GROUPS[part]
                refs[part] = ((feats[sel][:, :, cols] - mean[cols]) / std[cols])[:, :: self.down].astype(np.float32)
            entry = {"mean": mean, "std": std, "refs": refs, "rec": rec_arr, "thr": {}, "med": {}}
            # calibração: distância de janelas corretas a referências de OUTROS participantes
            idx = np.arange(len(sel))
            if len(idx) > self.calib_samples:
                idx = rng.choice(idx, self.calib_samples, replace=False)
            for part in BODY_PARTS:
                dists = []
                for k in idx:
                    mask = entry["rec"] != entry["rec"][k]
                    if mask.sum() == 0:
                        continue
                    dists.append(dtw_batch(refs[part][k], refs[part][mask], self.band).min())
                dists = np.array(dists)
                entry["thr"][part] = float(np.quantile(dists, self.quantile)) if len(dists) else float("nan")
                entry["med"][part] = float(np.median(dists)) if len(dists) else float("nan")
            self.data[ex] = entry
        return self

    # ------------------------------------------------------------ uso
    def has(self, exercise: str) -> bool:
        return exercise in self.data

    def score(self, exercise: str, feats: np.ndarray) -> dict:
        """feats: (W, N_FEATURES) SEM normalizar (saída de pose_features). Devolve razão por parte."""
        e = self.data.get(exercise)
        if e is None:
            return {p: float("nan") for p in BODY_PARTS}
        out = {}
        for part in BODY_PARTS:
            cols = FEATURE_GROUPS[part]
            q = ((feats[:, cols] - e["mean"][cols]) / e["std"][cols])[:: self.down].astype(np.float32)
            d = float(dtw_batch(q, e["refs"][part], self.band).min())
            out[part] = d / e["thr"][part] if e["thr"][part] and np.isfinite(e["thr"][part]) else float("nan")
        return out

    # ------------------------------------------------------------ disco
    def save(self, path: str | Path):
        with open(path, "wb") as f:
            pickle.dump(self.__dict__, f)

    @classmethod
    def load(cls, path: str | Path) -> "ReferenceModel":
        obj = cls()
        with open(path, "rb") as f:   # arquivo gerado por você mesmo no treino; não carregue de fontes desconhecidas
            obj.__dict__.update(pickle.load(f))
        return obj
