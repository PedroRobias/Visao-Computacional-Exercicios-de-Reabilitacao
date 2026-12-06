"""Gera um dataset SINTÉTICO, no formato do KERAAL, para testar o código sem baixar o dataset.

ATENÇÃO: os movimentos e os erros são inventados (variações dos 3 exemplos reais em samples/).
Serve APENAS para checar se o pipeline roda de ponta a ponta. NUNCA reporte, cite ou compare
métricas obtidas com esses dados: elas não dizem nada sobre o KERAAL real.

Uso:
    python scripts/make_demo_data.py --out demo_data
"""
import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import numpy as np

from keraal.config import EXERCISES, FPS
from keraal.skeleton import BLAZE_NAMES, load_blazepose_json

ROOT = Path(__file__).resolve().parents[1]
L_ARM, R_ARM = [13, 15, 17, 19, 21], [14, 16, 18, 20, 22]
UPPER = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
PARTS = ["LeftArm", "RightArm", "Spine"]
ASPECT = {"1A": 480 / 360, "2A": 480 / 360, "3": 960 / 544}


def make_variant(base, rng, aspect, style, error=None):
    T0 = len(base)
    T = int(T0 * style["speed"] * rng.uniform(0.95, 1.05))
    idx = np.linspace(0, T0 - 1, T)
    i0 = np.floor(idx).astype(int)
    i1 = np.minimum(i0 + 1, T0 - 1)
    w = (idx - i0)[:, None, None]
    a = (base[i0] * (1 - w) + base[i1] * w).astype(np.float64)
    a[..., 0] *= aspect
    c = a[:, [23, 24], :2].mean(1).mean(0)          # centro do quadril
    a[..., :2] = (a[..., :2] - c) * style["scale"] + c + style["offset"]
    span = None
    if error is not None:
        t0, t1 = int(T * rng.uniform(0.15, 0.4)), int(T * rng.uniform(0.6, 0.85))
        bump = np.zeros(T)
        bump[t0:t1] = np.hanning(t1 - t0)
        if error in ("LeftArm", "RightArm"):
            sh, chain = (11, L_ARM) if error == "LeftArm" else (12, R_ARM)
            ang = rng.choice([-1, 1]) * rng.uniform(0.6, 1.0) * bump
            for t in range(T):
                cth, sth = np.cos(ang[t]), np.sin(ang[t])
                for j in chain:
                    v = a[t, j, :2] - a[t, sh, :2]
                    a[t, j, :2] = a[t, sh, :2] + np.array([cth * v[0] - sth * v[1], sth * v[0] + cth * v[1]])
        else:  # Spine: o tronco inclina para o lado
            lean = rng.choice([-1, 1]) * rng.uniform(0.15, 0.3)
            hip_y = a[:, [23, 24], 1].mean(1)
            for j in UPPER:
                a[:, j, 0] += lean * bump * (hip_y - a[:, j, 1])
        span = (t0 / FPS, t1 / FPS)
    a += rng.normal(0, 0.002, a.shape)
    a[..., 0] /= aspect
    return a.astype(np.float32), span


def write_json(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = {}
    for t in range(len(arr)):
        frames[f"{t + 1}.0"] = {n: [round(float(v), 5) for v in arr[t, j]] for j, n in enumerate(BLAZE_NAMES)}
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"positions": frames}, f, separators=(",", ":"))


def write_anvil(path, dur, correct, part=None, etype="Error1", span=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    d = f"{dur:.2f}"
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', "<annotation>", "\t<head>", "\t</head>", "\t<body>",
             '\t\t<track name="Global evaluation" type="primary">', f'\t\t\t<el index="0" start="0" end="{d}">',
             f'\t\t\t\t<attribute name="evaluation">{"Correct" if correct else "Incorrect"}</attribute>',
             "\t\t\t</el>", "\t\t</track>", '\t\t<track name="Global error" type="primary">',
             f'\t\t\t<el index="0" start="0" end="{d}">',
             f'\t\t\t\t<attribute name="type">{"none" if correct else etype}</attribute>']
    if not correct:
        lines += ['\t\t\t\t<attribute name="Evaluation">LargeError</attribute>',
                  f'\t\t\t\t<attribute name="bodyPart">{part}</attribute>']
    lines += ["\t\t\t</el>", "\t\t</track>"]
    if not correct and span:
        lines += ['\t\t<track name="Temporal error" type="primary">',
                  f'\t\t\t<el index="0" start="{span[0]:.2f}" end="{span[1]:.2f}">',
                  f'\t\t\t\t<attribute name="type">{etype}</attribute>',
                  '\t\t\t\t<attribute name="Evaluation">LargeError</attribute>',
                  f'\t\t\t\t<attribute name="bodyPart">{part}</attribute>', "\t\t\t</el>", "\t\t</track>"]
    lines += ["\t</body>", "</annotation>"]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="demo_data")
    ap.add_argument("--samples", default=str(ROOT / "samples"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scale", type=float, default=1.0, help="multiplica o número de gravações")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    base = {ex: load_blazepose_json(Path(a.samples) / f"G3-BP-{ex}-P1T1-Unknown-C-0.json") for ex in EXERCISES}

    def style():
        return {"speed": rng.uniform(0.85, 1.3), "scale": rng.uniform(0.9, 1.1), "offset": rng.normal(0, 0.03, 2)}

    n = 0
    # grupos 1A (pacientes) e 2A (adultos): anotados em .anvil
    for grp, n_sub, n_rec, prefix in (("1A", 6, 8, "S"), ("2A", 4, 6, "R")):
        for s in range(1, n_sub + 1):
            st = style()
            for ex in EXERCISES:
                for rec in range(1, int(n_rec * a.scale) + 1):
                    bad = rng.random() < 0.5
                    part = PARTS[rng.integers(0, 3)] if bad else None
                    arr, span = make_variant(base[ex], rng, ASPECT[grp], st, part)
                    name = f"G{grp}-BP-{ex}-{prefix}{s}-{n + 1}"
                    write_json(out / f"group{grp}" / "blazepose" / ex / f"{name}.json", arr)
                    write_anvil(out / f"group{grp}" / "annotatorA" / ex / f"G{grp}-Video-{ex}-{prefix}{s}-{n + 1}.anvil",
                                len(arr) / FPS, not bad, part, f"Error{PARTS.index(part) + 1}" if bad else "", span)
                    n += 1
    # grupo 3: erros simulados, rótulo no nome do arquivo
    for p in range(1, 7):
        st = style()
        for ex in EXERCISES:
            for t in range(1, int(7 * a.scale) + 1):
                bad = t > 3
                part = PARTS[(t - 4) % 3] if bad else None
                arr, _ = make_variant(base[ex], rng, ASPECT["3"], st, part)
                label = f"Error{PARTS.index(part) + 1}" if bad else "C"
                write_json(out / "group3" / "blazepose" / f"G3-BP-{ex}-P{p}T{t}-{label}-{n + 1}.json", arr)
                n += 1
    # dica de rótulos do grupo 3 para a parte do corpo (vale só para os dados sintéticos)
    (out / "label_map.json").write_text(json.dumps({"correct": ["C"], "bodypart_by_token": {}}), encoding="utf-8")
    print(f"{n} gravações SINTÉTICAS criadas em {out}. Não use métricas destes dados em relatório nenhum.")


if __name__ == "__main__":
    main()
