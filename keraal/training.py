"""Laço de treino e experimento completo (treino -> limiar na validação -> teste -> baselines)."""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import BODY_PARTS, EXERCISES, WINDOW
from .dataset import IN_CHANNELS, KeraalWindows, compute_norm, make_items, window_label
from .evaluation import evaluate_net, evaluate_reference, pick_threshold, predict
from .features import FEATURE_NAMES
from .models import build_model
from .reference import ReferenceModel


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name: str = "auto") -> str:
    if name != "auto":
        return name
    return "cuda" if torch.cuda.is_available() else "cpu"


def item_labels(recs, items, window, use_spans, min_overlap):
    inc, bp = [], []
    for ri, s in items:
        y, b = window_label(recs[ri], s, window, use_spans, min_overlap)
        inc.append(y); bp.append(b)
    return np.array(inc, dtype=np.float32), np.array(bp, dtype=np.float32)


def multitask_loss(inc_logit, bp_logits, y, yb, pw_inc, pw_bp, lam=0.5, w=None):
    """w: peso por janela (ex.: reduz a influência do grupo 3). None = todas com peso 1."""
    if w is None:
        w = torch.ones_like(y)
    l_inc = F.binary_cross_entropy_with_logits(inc_logit, y, pos_weight=pw_inc, reduction="none")
    l_inc = (l_inc * w).sum() / w.sum().clamp(min=1e-6)
    mask = (yb >= 0).float() * w[:, None]
    l_bp = F.binary_cross_entropy_with_logits(bp_logits, yb.clamp(min=0), reduction="none", pos_weight=pw_bp)
    l_bp = (l_bp * mask).sum() / mask.sum().clamp(min=1e-6)
    return l_inc + lam * l_bp


def train_model(model_name, train_recs, val_recs, epochs=60, batch=64, lr=1e-3, wd=1e-2,
                window=WINDOW, stride=8, patience=10, device="cpu", seed=0,
                use_spans=True, min_overlap=0.25, g3_weight=0.3, keep_best=False, verbose=True):
    set_seed(seed)
    items_tr = make_items(train_recs, window, stride)
    mean, std = compute_norm(train_recs, items_tr, window)
    ds_tr = KeraalWindows(train_recs, items_tr, mean, std, window, train=True, seed=seed,
                          use_spans=use_spans, min_overlap=min_overlap)
    items_va = make_items(val_recs, window, stride) if val_recs else []
    ds_va = KeraalWindows(val_recs, items_va, mean, std, window, train=False,
                          use_spans=use_spans, min_overlap=min_overlap) if val_recs else None

    y_tr, yb_tr = item_labels(train_recs, items_tr, window, use_spans, min_overlap)
    rec_w = torch.tensor([g3_weight if r.group == "3" else 1.0 for r in train_recs], dtype=torch.float32, device=device)
    n_pos, n_neg = float(y_tr.sum()), float(len(y_tr) - y_tr.sum())
    pw_inc = torch.tensor(float(np.clip(n_neg / max(n_pos, 1.0), 0.2, 10.0)), device=device)
    known = yb_tr >= 0
    pw_bp = torch.tensor(
        [float(np.clip(((yb_tr[:, k] == 0) & known[:, k]).sum() / max(((yb_tr[:, k] == 1) & known[:, k]).sum(), 1), 1.0, 10.0))
         for k in range(3)], device=device)
    if verbose:
        print(f"  janelas treino: {len(items_tr)} (incorretas: {int(n_pos)}), validação: {len(items_va)}")
        if any(r.group == "3" for r in train_recs):
            print(f"  peso das janelas do grupo 3 na perda: {g3_weight}")

    model = build_model(model_name, IN_CHANNELS).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    loader = torch.utils.data.DataLoader(ds_tr, batch_size=batch, shuffle=True, drop_last=len(ds_tr) > batch)
    best, best_state, best_ep, bad = float("inf"), None, 0, 0
    hist = {"train": [], "val": []}
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for x, y, yb, ri in loader:
            x, y, yb = x.to(device), y.to(device), yb.to(device)
            inc, bp = model(x)
            loss = multitask_loss(inc, bp, y, yb, pw_inc, pw_bp, w=rec_w[ri.to(device)])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(x); n += len(x)
        hist["train"].append(tot / max(n, 1))
        if ds_va is not None and len(ds_va):
            model.eval()
            vt, vn = 0.0, 0
            with torch.no_grad():
                for x, y, yb, _ in torch.utils.data.DataLoader(ds_va, batch_size=128):
                    x, y, yb = x.to(device), y.to(device), yb.to(device)
                    inc, bp = model(x)
                    vt += float(multitask_loss(inc, bp, y, yb, pw_inc, pw_bp)) * len(x); vn += len(x)
            v = vt / max(vn, 1)
            hist["val"].append(v)
            sched.step(v)
            if v < best - 1e-4:
                best, best_state, best_ep, bad = v, copy.deepcopy(model.state_dict()), ep, 0
            else:
                bad += 1
        if verbose and (ep == 1 or ep % 5 == 0):
            print(f"  época {ep:3d} | treino {hist['train'][-1]:.4f} | val {hist['val'][-1] if hist['val'] else float('nan'):.4f}"
                  f" | {time.time() - t0:.0f}s")
        if ds_va is not None and bad >= patience:
            if verbose:
                print(f"  parada antecipada na época {ep} (melhor: {best_ep})")
            break
    # Por padrão fica com o modelo da ÚLTIMA época. A validação tem poucos participantes e é de outro
    # domínio (pacientes) que boa parte do treino; escolher a "melhor perda de validação" pegava a época 1.
    if keep_best and best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    thr = 0.5
    if ds_va is not None and len(ds_va):
        pv = predict(model, ds_va, device)
        thr = pick_threshold(pv["y"], pv["p"])
    return model, {"mean": mean, "std": std, "thr_inc": thr, "history": hist, "best_epoch": best_ep}


def save_checkpoint(path, model, info, model_name, window, extra=None):
    torch.save({
        "state": model.state_dict(), "model": model_name, "in_ch": IN_CHANNELS, "window": window,
        "mean": torch.tensor(info["mean"]), "std": torch.tensor(info["std"]),
        "thr_inc": float(info["thr_inc"]), "thr_bp": 0.5,
        "exercises": EXERCISES, "feature_names": FEATURE_NAMES, "body_parts": BODY_PARTS,
        "extra": json.dumps(extra or {}),
    }, path)


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=True)
    model = build_model(ck["model"], ck["in_ch"]).to(device)
    model.load_state_dict(ck["state"])
    model.eval()
    meta = {
        "window": int(ck["window"]), "mean": ck["mean"].numpy(), "std": ck["std"].numpy(),
        "thr_inc": float(ck["thr_inc"]), "thr_bp": float(ck["thr_bp"]),
        "model": ck["model"], "extra": json.loads(ck.get("extra", "{}")),
    }
    return model, meta


def _clean(d):
    if isinstance(d, dict):
        return {k: _clean(v) for k, v in d.items() if k != "pred"}
    if isinstance(d, (np.floating, np.integer)):
        return d.item()
    if isinstance(d, float) and (d != d):
        return None
    return d


def run_experiment(model_name, train_recs, val_recs, test_recs, out_dir=None, device="cpu", args=None, verbose=True):
    """Treina, escolhe o limiar na validação, avalia no teste e compara com os baselines."""
    args = args or {}
    kw = {k: args[k] for k in ("epochs", "batch", "lr", "window", "stride", "patience", "seed",
                               "use_spans", "min_overlap", "g3_weight", "keep_best") if k in args}
    window = kw.get("window", WINDOW)
    model, info = train_model(model_name, train_recs, val_recs, device=device, verbose=verbose, **kw)
    ev = {k: v for k, v in kw.items() if k in ("window", "stride", "use_spans", "min_overlap")}
    res = {"model": model_name, "thr_inc": info["thr_inc"], "best_epoch": info["best_epoch"],
           "n_recordings": {"train": len(train_recs), "val": len(val_recs), "test": len(test_recs)}}
    if test_recs:
        net = evaluate_net(model, test_recs, info["mean"], info["std"], info["thr_inc"], device=device, **ev)
        res["net"] = {k: v for k, v in net.items() if k != "pred"}
    ref = ReferenceModel(window=window).fit(train_recs, seed=kw.get("seed", 0))
    if test_recs:
        res["reference_dtw"] = evaluate_reference(ref, test_recs, **ev)
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        save_checkpoint(out / "model.pt", model, info, model_name, window, extra={"args": {k: str(v) for k, v in args.items()}})
        ref.save(out / "reference.pkl")
        with open(out / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(_clean(res), f, indent=2, ensure_ascii=False)
        with open(out / "split.json", "w", encoding="utf-8") as f:
            json.dump({"train": sorted({r.subject_key for r in train_recs}), "val": sorted({r.subject_key for r in val_recs}),
                       "test": sorted({r.subject_key for r in test_recs})}, f, indent=2)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            plt.figure(figsize=(5, 3))
            plt.plot(info["history"]["train"], label="treino")
            if info["history"]["val"]:
                plt.plot(info["history"]["val"], label="validação")
            plt.xlabel("época"); plt.ylabel("perda"); plt.legend(); plt.tight_layout()
            plt.savefig(out / "curvas.png", dpi=120); plt.close()
        except Exception:
            pass
    return model, info, ref, res
