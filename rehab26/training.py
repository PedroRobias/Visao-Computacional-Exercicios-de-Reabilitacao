"""Treino, validação cruzada deixando uma pessoa de fora e baseline de regressão logística."""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from keraal.evaluation import pick_threshold
from keraal.training import pick_device, set_seed

from .config import EXERCISES, SEQ_LEN
from .data import IN_CHANNELS, RepDataset, compute_norm, person_folds, select, _rep_features
from .evaluation import summarize
from .features import FEATURE_NAMES
from .models import build_model


def multitask_loss(inc_logit, err_logits, y, err, mask, pw_inc, lam=0.5):
    l_inc = F.binary_cross_entropy_with_logits(inc_logit, y, pos_weight=pw_inc)
    l_err = F.binary_cross_entropy_with_logits(err_logits, err, reduction="none")
    l_err = (l_err * mask).sum() / mask.sum().clamp(min=1e-6)
    return l_inc + lam * l_err


def thresholds_by_exercise(val, p) -> dict:
    """Limiar por exercício, escolhido na validação (a pessoa de teste nunca entra aqui).

    Um limiar único é puxado pelo exercício cujas probabilidades ficam mais altas ou mais baixas.
    Exercício sem as duas classes na validação fica de fora e usa o limiar global."""
    y = np.array([s.inc for s in val])
    ex = np.array([s.exercise for s in val])
    p = np.asarray(p)
    out = {}
    for e in EXERCISES:
        m = ex == e
        if m.sum() and len(np.unique(y[m])) == 2:
            out[e] = float(pick_threshold(y[m], p[m]))
    return out


def _thr_vector(samples, info, mode="fixed"):
    """Limiar de cada amostra.

    'fixed' (padrão): 0,5 para todas. Com as classes equilibradas e a escolha por uma única pessoa de
    validação, os limiares escolhidos variaram muito entre folds e pioraram o resultado.
    'exercise': o limiar do exercício, escolhido na validação. 'global': um limiar único da validação."""
    if mode == "fixed":
        return np.full(len(samples), 0.5, np.float32)
    g = float(info["thr"])
    if mode == "global":
        return np.full(len(samples), g, np.float32)
    ex = info.get("thr_ex", {})
    return np.array([ex.get(s.exercise, g) for s in samples], np.float32)


@torch.no_grad()
def predict(model, samples, mean, std, mode, seq_len, device="cpu", batch=128):
    model.eval()
    ds = RepDataset(samples, mean, std, mode, seq_len, train=False)
    P, E = [], []
    for x, *_ in torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False):
        inc, err = model(x.to(device))
        P.append(torch.sigmoid(inc).cpu().numpy())
        E.append(torch.sigmoid(err).cpu().numpy())
    return (np.concatenate(P) if P else np.zeros(0)), (np.concatenate(E) if E else np.zeros((0, 1)))


def train_net(model_name, train, val, n_err, mode="seq", seq_len=SEQ_LEN, epochs=60, batch=64, lr=1e-3,
              wd=1e-2, patience=10, seed=0, device="cpu", keep_best=True, verbose=True):
    set_seed(seed)
    mean, std = compute_norm(train, mode, seq_len)
    ds_tr = RepDataset(train, mean, std, mode, seq_len, train=True, seed=seed)
    ds_va = RepDataset(val, mean, std, mode, seq_len, train=False) if val else None
    y = np.array([s.inc for s in train], np.float32)
    pw = torch.tensor(float(np.clip((len(y) - y.sum()) / max(y.sum(), 1.0), 0.2, 10.0)), device=device)
    model = build_model(model_name, IN_CHANNELS, n_err).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    loader = torch.utils.data.DataLoader(ds_tr, batch_size=batch, shuffle=True, drop_last=len(ds_tr) > batch)
    best, best_state, best_ep, bad, hist, t0 = float("inf"), None, 0, 0, {"train": [], "val": []}, time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for x, yy, err, mask, _ in loader:
            x, yy, err, mask = x.to(device), yy.to(device), err.to(device), mask.to(device)
            inc, el = model(x)
            loss = multitask_loss(inc, el, yy, err, mask, pw)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(x); n += len(x)
        hist["train"].append(tot / max(n, 1))
        if ds_va is not None and len(ds_va):
            model.eval()
            vt, vn = 0.0, 0
            with torch.no_grad():
                for x, yy, err, mask, _ in torch.utils.data.DataLoader(ds_va, batch_size=128):
                    x, yy, err, mask = x.to(device), yy.to(device), err.to(device), mask.to(device)
                    inc, el = model(x)
                    vt += float(multitask_loss(inc, el, yy, err, mask, pw)) * len(x); vn += len(x)
            v = vt / max(vn, 1)
            hist["val"].append(v)
            sched.step(v)
            if v < best - 1e-4:
                best, best_state, best_ep, bad = v, copy.deepcopy(model.state_dict()), ep, 0
            else:
                bad += 1
        if verbose and (ep == 1 or ep % 5 == 0):
            print(f"    época {ep:3d} | treino {hist['train'][-1]:.4f} | val {hist['val'][-1] if hist['val'] else float('nan'):.4f} | {time.time() - t0:.0f}s")
        if ds_va is not None and bad >= patience:
            if verbose:
                print(f"    parada antecipada na época {ep} (melhor: {best_ep})")
            break
    if keep_best and best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    thr, thr_ex = 0.5, {}
    if val:
        pv, _ = predict(model, val, mean, std, mode, seq_len, device)
        thr = pick_threshold(np.array([s.inc for s in val]), pv)
        thr_ex = thresholds_by_exercise(val, pv)
    return model, {"mean": mean, "std": std, "thr": thr, "thr_ex": thr_ex, "history": hist, "best_epoch": best_ep}


# ---------------------------------------------------------------- baseline: regressão logística

def _flat_features(s, mode, seq_len=16):
    """16 pontos no tempo por canal + mínimo, máximo e média (como baseline clássico). 'frame': só o quadro de pico."""
    f = _rep_features(s, mode, seq_len)
    if mode == "frame":
        return f[0]
    return np.concatenate([f.reshape(-1), f.min(0), f.max(0), f.mean(0)])


class LogRegBaseline:
    """Um classificador por exercício para 'incorreta?' e um por código de erro do exercício."""

    def __init__(self, vocab, mode="seq", C=0.1):
        self.vocab, self.mode, self.C = vocab, mode, C
        self.inc, self.err = {}, {}

    def _xy(self, samples):
        X = np.stack([_flat_features(s, self.mode) for s in samples]) if samples else np.zeros((0, 1))
        return X

    def fit(self, samples, seed=0):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=2000, class_weight="balanced", random_state=seed))
        for ex in EXERCISES:
            sub = [s for s in samples if s.exercise == ex]
            if not sub:
                continue
            X = self._xy(sub)
            y = np.array([s.inc for s in sub])
            if len(np.unique(y)) == 2:
                self.inc[ex] = mk().fit(X, y)
            for k, name in enumerate(self.vocab):
                if not name.startswith(ex + ":"):
                    continue
                yk = np.array([s.err[k] for s in sub]).astype(int)
                if len(np.unique(yk)) == 2:
                    self.err[(ex, k)] = mk().fit(X, yk)
        return self

    def predict(self, samples):
        p = np.full(len(samples), 0.5, np.float32)
        e = np.zeros((len(samples), len(self.vocab)), np.float32)
        for ex in EXERCISES:
            ids = [i for i, s in enumerate(samples) if s.exercise == ex]
            if not ids:
                continue
            X = self._xy([samples[i] for i in ids])
            if ex in self.inc:
                p[ids] = self.inc[ex].predict_proba(X)[:, 1]
            for (ex2, k), m in self.err.items():
                if ex2 == ex:
                    e[ids, k] = m.predict_proba(X)[:, 1]
        return p, e


def fit_logreg_threshold(model, val):
    p, _ = model.predict(val)
    return pick_threshold(np.array([s.inc for s in val]), p)


# ---------------------------------------------------------------- experimento (CV por pessoa)

def _collect(samples, p, e, thr, fold):
    n = len(samples)
    return {
        "p": np.asarray(p, np.float32), "thr": np.full(n, thr, np.float32), "err_p": np.asarray(e, np.float32),
        "y": np.array([s.inc for s in samples]), "err_true": np.stack([s.err for s in samples]) if n else np.zeros((0, 1)),
        "err_mask": np.stack([s.err_mask for s in samples]) if n else np.zeros((0, 1)),
        "intended": np.array([s.intended for s in samples]), "exercise": np.array([s.exercise for s in samples]),
        "view": np.array([s.view_angle for s in samples]), "cam": np.array([s.cam for s in samples]),
        "person": np.array([s.person for s in samples]), "rep_key": np.array([s.rep_key for s in samples]),
        "fold": np.full(n, fold),
    }


def _concat(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def run_experiment(samples, vocab, model_name="cnn1d", mode="seq", folds="all", test_person=None, val_person=None,
                   out_dir=None, device="cpu", args=None, verbose=True, thr_mode="fixed", **train_kw):
    """Treina por pessoa deixada de fora e avalia só em quem não foi visto (nem no treino, nem na validação)."""
    persons = sorted({s.person for s in samples})
    plan = person_folds(persons)
    if test_person:
        if test_person not in persons:
            raise ValueError(f"--test-person inválido. Pessoas: {persons}")
        val_p = val_person or persons[(persons.index(test_person) + 1) % len(persons)]
        if val_p not in persons or val_p == test_person:
            raise ValueError(f"--val-person inválido. Pessoas: {persons}")
        plan = [([p for p in persons if p not in (test_person, val_p)], [val_p], [test_person])]
    elif folds != "all":
        plan = plan[: int(folds)]
    parts, fold_info, last = [], [], None
    for fi, (tr_p, va_p, te_p) in enumerate(plan):
        tr, va, te = select(samples, tr_p), select(samples, va_p), select(samples, te_p)
        if verbose:
            print(f"\n[fold {fi + 1}/{len(plan)}] treino {tr_p} | validação {va_p} | teste {te_p}  "
                  f"({len(tr)}/{len(va)}/{len(te)} amostras)")
        if model_name == "logreg":
            m = LogRegBaseline(vocab, mode).fit(tr, seed=train_kw.get("seed", 0))
            thr = fit_logreg_threshold(m, va) if va else 0.5
            thr_ex = thresholds_by_exercise(va, m.predict(va)[0]) if va else {}
            p, e = m.predict(te)
            info, net = {"thr": thr, "thr_ex": thr_ex}, m
        else:
            net, info = train_net(model_name, tr, va, len(vocab), mode=mode, device=device, verbose=verbose, **train_kw)
            p, e = predict(net, te, info["mean"], info["std"], mode, train_kw.get("seq_len", SEQ_LEN), device)
        parts.append(_collect(te, p, e, _thr_vector(te, info, thr_mode), fi))
        fold_info.append({"train": tr_p, "val": va_p, "test": te_p, "thr": float(info["thr"]),
                          "thr_ex": {k: float(v) for k, v in info.get("thr_ex", {}).items()},
                          "best_epoch": info.get("best_epoch")})
        last = (net, info)
    pred = _concat(parts)
    res = summarize(pred, vocab)
    res["config"] = {"model": model_name, "mode": mode, "folds": fold_info, "thr_mode": thr_mode, "n_error_codes": len(vocab),
                     "args": {k: str(v) for k, v in (args or {}).items()}}
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False, default=float)
        np.savez_compressed(out / "predictions.npz", **{k: v for k, v in pred.items()})
        if model_name != "logreg" and last:
            net, info = last
            torch.save({"state": net.state_dict(), "model": model_name, "mode": mode, "in_ch": IN_CHANNELS,
                        "n_err": len(vocab), "vocab": vocab, "mean": torch.tensor(info["mean"]), "std": torch.tensor(info["std"]),
                        "thr": float(info["thr"]), "thr_ex": {k: float(v) for k, v in info.get("thr_ex", {}).items()},
                        "feature_names": FEATURE_NAMES, "exercises": EXERCISES,
                        "note": "pesos do ÚLTIMO fold (só para inspeção); a métrica vem de todos os folds"},
                       out / "model_last_fold.pt")
    return res, pred
