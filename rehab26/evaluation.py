"""Métricas do REHAB26: detecção de erro, nomeação do erro, por exercício, por vista e por câmera."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from keraal.evaluation import inc_metrics

from .config import VIEW_BINS


def _auc(y, p):
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None


def detection(y, p, thr) -> dict:
    """AUC, acurácia balanceada, recall ("erros detectados") e especificidade ("repetições boas deixadas em paz")."""
    y = np.asarray(y).astype(int)
    thr = np.broadcast_to(np.asarray(thr, dtype=float), y.shape)
    pred = (np.asarray(p) >= thr).astype(int)
    m = inc_metrics(y, p, float(np.mean(thr)))
    pos, neg = y == 1, y == 0
    m["recall"] = float(pred[pos].mean()) if pos.any() else None
    m["specificity"] = float((1 - pred[neg]).mean()) if neg.any() else None
    if m["recall"] is not None and m["specificity"] is not None:
        m["bal_acc"] = (m["recall"] + m["specificity"]) / 2
    m["acc"] = float((pred == y).mean()) if len(y) else None
    m["false_alarm_rate"] = None if m["specificity"] is None else 1 - m["specificity"]
    # precisão e F1 com o limiar de CADA amostra (inc_metrics usa a média dos limiares)
    tp, fp, fn = int(((pred == 1) & pos).sum()), int(((pred == 1) & neg).sum()), int(((pred == 0) & pos).sum())
    m["precision"] = tp / (tp + fp) if tp + fp else 0.0
    m["f1"] = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return _none_nan(m)


def _none_nan(d):
    return {k: (None if isinstance(v, float) and v != v else v) for k, v in d.items()}


def naming(err_p, err_mask, intended, err_true, inc) -> dict:
    """Nomeação do erro entre as repetições realmente incorretas.

    top1_intended: o erro de maior probabilidade (só entre os códigos do próprio exercício) é o pretendido.
    top1_any: é qualquer um dos erros anotados (pretendido ou adicional).
    O acaso é 1/(nº de códigos do exercício) = 20% com 5 erros."""
    m = (np.asarray(inc) == 1) & (np.asarray(intended) >= 0)
    if not m.any():
        return {"n": 0}
    P = np.where(err_mask[m] > 0, err_p[m], -1.0)
    top = P.argmax(1)
    return {
        "n": int(m.sum()),
        "top1_intended": float((top == intended[m]).mean()),
        "top1_any": float(err_true[m][np.arange(m.sum()), top].mean()),
        "chance": float(np.mean(1.0 / np.maximum(err_mask[m].sum(1), 1))),
    }


def per_error_auc(err_p, err_true, err_mask, vocab) -> dict:
    """AUC de cada código dentro das repetições do seu exercício (corretas e incorretas)."""
    out = {}
    for k, name in enumerate(vocab):
        m = err_mask[:, k] > 0
        if m.sum() and len(np.unique(err_true[m, k])) == 2:
            out[name] = {"n": int(m.sum()), "pos": int(err_true[m, k].sum()), "auc": _auc(err_true[m, k], err_p[m, k])}
        else:
            out[name] = {"n": int(m.sum()), "pos": int(err_true[m, k].sum()) if m.any() else 0, "auc": None}
    return out


def fuse_cameras(rep_key, p, y):
    """Média das probabilidades das câmeras de uma mesma repetição."""
    keys = {}
    for i, k in enumerate(rep_key):
        keys.setdefault(k, []).append(i)
    ids = list(keys.values())
    return np.array([np.mean(p[i]) for i in ids]), np.array([y[i[0]] for i in ids]), [rep_key[i[0]] for i in ids], ids


def summarize(pred: dict, vocab: list[str]) -> dict:
    """pred: dict de arrays alinhados por amostra:
    p, y, thr, err_p, err_true, err_mask, intended, exercise, view, cam, person, rep_key, fold."""
    y, p, thr = pred["y"], pred["p"], pred["thr"]
    out = {"overall": detection(y, p, thr), "naming": naming(pred["err_p"], pred["err_mask"], pred["intended"], pred["err_true"], y),
           "per_error_auc": per_error_auc(pred["err_p"], pred["err_true"], pred["err_mask"], vocab)}
    out["by_exercise"], out["by_view"], out["by_cam"], out["by_person"], out["by_fold"] = {}, {}, {}, {}, {}
    ex = np.asarray(pred["exercise"])
    for e in sorted(set(ex)):
        m = ex == e
        out["by_exercise"][e] = {"detection": detection(y[m], p[m], thr[m]),
                                 "naming": naming(pred["err_p"][m], pred["err_mask"][m], pred["intended"][m], pred["err_true"][m], y[m])}
    view = np.abs(np.asarray(pred["view"]))
    for lo, hi in VIEW_BINS:
        m = (view >= lo) & (view < hi)
        if m.sum():
            out["by_view"][f"|vista| {lo}-{min(hi, 180)}"] = {"detection": detection(y[m], p[m], thr[m]),
                                                              "naming": naming(pred["err_p"][m], pred["err_mask"][m], pred["intended"][m], pred["err_true"][m], y[m])}
    for c in sorted(set(pred["cam"])):
        m = np.asarray(pred["cam"]) == c
        out["by_cam"][f"cam{c}"] = detection(y[m], p[m], thr[m])
    for who in sorted(set(pred["person"])):
        m = np.asarray(pred["person"]) == who
        out["by_person"][who] = detection(y[m], p[m], thr[m])
    for f in sorted(set(pred["fold"])):
        m = np.asarray(pred["fold"]) == f
        out["by_fold"][str(f)] = detection(y[m], p[m], thr[m])
    # comparação com limiar fixo em 0,5 e AUC médio dos exercícios (nenhum dos dois depende da validação)
    out["fixed_0.5"] = {"overall": detection(y, p, 0.5),
                        "by_exercise": {e: detection(y[ex == e], p[ex == e], 0.5) for e in sorted(set(ex))}}
    aucs = [v["detection"].get("auc") for v in out["by_exercise"].values() if v["detection"].get("auc") is not None]
    out["auc_mean_by_exercise"] = float(np.mean(aucs)) if aucs else None
    pf, yf, _, ids = fuse_cameras(list(pred["rep_key"]), p, y)
    tf = np.array([np.mean(thr[i]) for i in ids])
    out["fused_cameras"] = detection(yf, pf, tf)
    return out


def format_report(res: dict) -> str:
    def f(v, nd=3):
        return "  n/d " if v is None else f"{v:.{nd}f}"

    def line(name, d):
        return (f"{name:<22} n={d['n']:<5} AUC {f(d.get('auc'))} | bal.acc {f(d.get('bal_acc'))} | "
                f"detectou {f(d.get('recall'))} | boas intactas {f(d.get('specificity'))} | "
                f"acc {f(d.get('acc'))} (maioria {f(d.get('acc_majority_baseline'))})")

    L = ["=== RESULTADO (pessoas nunca vistas) ===", line("geral", res["overall"])]
    nm = res["naming"]
    if nm.get("n"):
        L.append(f"nomear o erro: top1={f(nm['top1_intended'])} (qualquer anotado {f(nm['top1_any'])}; acaso {f(nm['chance'])}) em {nm['n']} repetições incorretas")
    L.append(line("câmeras fundidas", res["fused_cameras"]))
    L.append("-- por exercício")
    for k, v in res["by_exercise"].items():
        L.append(line(k, v["detection"]) + (f" | nomear {f(v['naming'].get('top1_intended'))}" if v["naming"].get("n") else ""))
    L.append("-- por ângulo de vista (|graus|)")
    for k, v in res["by_view"].items():
        L.append(line(k, v["detection"]) + (f" | nomear {f(v['naming'].get('top1_intended'))}" if v["naming"].get("n") else ""))
    L.append("-- por câmera")
    for k, v in res["by_cam"].items():
        L.append(line(k, v))
    L.append("-- por pessoa (teste)")
    for k, v in res["by_person"].items():
        L.append(line(k, v))
    fx = res.get("fixed_0.5")
    if fx:
        L.append("-- com limiar fixo 0,5 (comparação com o limiar escolhido na validação)")
        L.append(line("geral @0,5", fx["overall"]))
        for k, v in fx["by_exercise"].items():
            L.append(line(f"{k} @0,5", v))
    if res.get("auc_mean_by_exercise") is not None:
        L.append(f"AUC médio dos exercícios (não depende do limiar): {f(res['auc_mean_by_exercise'])}")
    cfg = res.get("config", {})
    L.append(f"modo de limiar: {cfg.get('thr_mode', 'global')}")
    for fd in cfg.get("folds", []):
        L.append(f"  fold (teste {fd['test']}): limiar global {fd['thr']:.2f} | por exercício {fd.get('thr_ex') or '-'}")
    return "\n".join(L)
