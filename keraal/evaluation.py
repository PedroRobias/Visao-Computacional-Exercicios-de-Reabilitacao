"""Métricas e avaliação (rede e método de referência) com baselines."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)

from .config import BODY_PARTS, WINDOW
from .dataset import KeraalWindows, cut_window, make_items
from .features import pose_features


@torch.no_grad()
def predict(model, dataset, device="cpu", batch_size=128):
    model.eval()
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
    P, B, Y, YB, R = [], [], [], [], []
    for x, y, yb, ri in loader:
        inc, bp = model(x.to(device))
        P.append(torch.sigmoid(inc).cpu().numpy())
        B.append(torch.sigmoid(bp).cpu().numpy())
        Y.append(y.numpy())
        YB.append(yb.numpy())
        R.append(ri.numpy())
    cat = lambda L: np.concatenate(L) if L else np.zeros(0)
    return {"p": cat(P), "bp_p": np.concatenate(B) if B else np.zeros((0, 3)), "y": cat(Y),
            "bp_y": np.concatenate(YB) if YB else np.zeros((0, 3)), "rec": cat(R).astype(int)}


def _safe_auc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def pick_threshold(y, p) -> float:
    """Limiar que maximiza a acurácia balanceada (usar SEMPRE no conjunto de validação)."""
    if len(np.unique(y)) < 2:
        return 0.5
    best, best_t = -1.0, 0.5
    for t in np.linspace(0.05, 0.95, 37):
        s = balanced_accuracy_score(y, p >= t)
        if s > best:
            best, best_t = s, float(t)
    return best_t


def inc_metrics(y, p, thr) -> dict:
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= thr).astype(int)
    out = {
        "n": int(len(y)), "pos_rate": float(y.mean()) if len(y) else float("nan"), "thr": float(thr),
        "auc": _safe_auc(y, p),
        "ap": float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
        "bal_acc": float(balanced_accuracy_score(y, pred)) if len(np.unique(y)) == 2 else float("nan"),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "acc": float((pred == y).mean()) if len(y) else float("nan"),
    }
    # baseline "sempre a classe mais comum": o número a superar em acurácia simples
    out["acc_majority_baseline"] = float(max(y.mean(), 1 - y.mean())) if len(y) else float("nan")
    return out


def bp_metrics(bp_y, bp_p, y_inc, thr=0.5) -> dict:
    """Localização do erro: só nas janelas incorretas com a parte do corpo conhecida."""
    out = {}
    for k, name in enumerate(BODY_PARTS):
        m = (np.asarray(y_inc) == 1) & (bp_y[:, k] >= 0)
        if m.sum() == 0:
            out[name] = {"support": 0}
            continue
        y, p = bp_y[m, k].astype(int), bp_p[m, k]
        out[name] = {
            "support": int(m.sum()), "pos": int(y.sum()), "auc": _safe_auc(y, p),
            "f1": float(f1_score(y, p >= thr, zero_division=0)),
            "precision": float(precision_score(y, p >= thr, zero_division=0)),
            "recall": float(recall_score(y, p >= thr, zero_division=0)),
        }
    return out


def recording_level(pred: dict, recs, thr) -> dict:
    """Agrega as janelas de cada gravação (média das probabilidades) e avalia por gravação."""
    by = {}
    for ri, p in zip(pred["rec"], pred["p"]):
        by.setdefault(ri, []).append(p)
    ids = sorted(by)
    y = np.array([recs[i].inc for i in ids])
    p = np.array([np.mean(by[i]) for i in ids])
    return inc_metrics(y, p, thr)


def evaluate_net(model, recs, mean, std, thr, window=WINDOW, stride=8, device="cpu",
                 use_spans=True, min_overlap=0.25) -> dict:
    items = make_items(recs, window, stride)
    ds = KeraalWindows(recs, items, mean, std, window, train=False, use_spans=use_spans, min_overlap=min_overlap)
    pred = predict(model, ds, device)
    return {
        "window_level": inc_metrics(pred["y"], pred["p"], thr),
        "recording_level": recording_level(pred, recs, thr),
        "body_part": bp_metrics(pred["bp_y"], pred["bp_p"], pred["y"]),
        "pred": pred,
    }


def evaluate_reference(ref, recs, window=WINDOW, stride=8, use_spans=True, min_overlap=0.25) -> dict:
    """Avalia o método de referência (DTW) com os mesmos rótulos de janela da rede."""
    from .dataset import window_label

    ys, bys, scores = [], [], []
    for ri, r in enumerate(recs):
        if not ref.has(r.exercise):
            continue
        for s in range(0, max(1, len(r.xy) - window + 1), stride):
            y, bp = window_label(r, s, window, use_spans, min_overlap)
            f = pose_features(cut_window(r.xy, s, window, window))
            sc = ref.score(r.exercise, f)
            ys.append(y); bys.append(bp); scores.append([sc[p] for p in BODY_PARTS])
    if not ys:
        return {"note": "sem janelas avaliáveis (faltam gravações corretas por exercício no treino)"}
    ys, bys, scores = np.array(ys), np.array(bys), np.array(scores)
    overall = np.nanmax(scores, axis=1)
    overall = np.nan_to_num(overall, nan=0.0)
    out = {"window_level": inc_metrics(ys, overall / (1 + overall), 0.5), "body_part": {}}
    out["window_level"]["thr"] = 1.0   # razão 1.0 corresponde a p = 0.5
    for k, name in enumerate(BODY_PARTS):
        m = (ys == 1) & (bys[:, k] >= 0)
        if m.sum() == 0:
            out["body_part"][name] = {"support": 0}
            continue
        sc = np.nan_to_num(scores[m, k], nan=0.0)
        yy = bys[m, k].astype(int)
        out["body_part"][name] = {
            "support": int(m.sum()), "pos": int(yy.sum()), "auc": _safe_auc(yy, sc),
            "f1": float(f1_score(yy, sc > 1.0, zero_division=0)),
        }
    return out
