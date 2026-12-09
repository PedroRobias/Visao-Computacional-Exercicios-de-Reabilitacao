"""Gera dados SINTÉTICOS no formato do REHAB26-ViewAngles, só para testar o código.

As métricas obtidas com estes dados não significam nada. Estrutura criada:
    <out>/Segmentation.csv, <out>/Error_types.csv, <out>/mediapipe/<ExN>/<video_id>_cam<1|2|3>_<2d|3d>.npy
"""
import _bootstrap  # noqa: F401
import argparse
import csv
from pathlib import Path

import numpy as np

CAM_OFFSET = {1: 0, 2: 45, 3: 90}
ERR = {  # exercise_id -> (nome, [(código, descrição)])
    1: ("arm_abduction", [("A1", "arm drift forward"), ("A2", "shoulder elevation"), ("A3", "head tilt"),
                          ("A4", "limited range"), ("A5", "bent elbow")]),
    6: ("squat", [("S1", "knee valgus"), ("S2", "trunk lean"), ("S3", "shallow depth"),
                  ("S4", "knees past toes"), ("S5", "heel rise")]),
    7: ("shoulder_extension", [("E1", "trunk lean"), ("E2", "shoulder elevation"), ("E3", "trunk rotation"),
                               ("E4", "bent elbow"), ("E5", "arm drift sideways")]),
}


def base_pose():
    P = np.zeros((33, 3), np.float32)           # x (direita +), y (para baixo +), z (para a câmera +)
    P[:] = [0.0, -0.3, 0.0]
    def put(i, x, y, z=0.0):
        P[i] = [x, y, z]
    put(0, 0, -0.72); put(7, -0.08, -0.68); put(8, 0.08, -0.68)
    put(11, -0.2, -0.5); put(12, 0.2, -0.5); put(13, -0.22, -0.25); put(14, 0.22, -0.25)
    put(15, -0.23, 0.0); put(16, 0.23, 0.0)
    put(23, -0.1, 0.0); put(24, 0.1, 0.0); put(25, -0.1, 0.45); put(26, 0.1, 0.45)
    put(27, -0.1, 0.9); put(28, 0.1, 0.9); put(29, -0.1, 0.93, -0.05); put(30, 0.1, 0.93, -0.05)
    put(31, -0.1, 0.95, 0.12); put(32, 0.1, 0.95, 0.12)
    return P


def rep_frames(ex_id, err, n, rng):
    """Uma repetição (n quadros) do exercício, com o erro `err` (código ou None)."""
    out = np.repeat(base_pose()[None], n, 0)
    t = np.linspace(0, 1, n)
    s = np.sin(np.pi * t)
    for k in range(n):
        P = out[k]
        a = s[k]
        if ex_id == 1:
            amp = 0.9 if err != "A4" else 0.35
            ang = amp * a * np.pi / 2
            L = 0.25
            el = P[12] + [L * np.sin(ang), L * np.cos(ang), 0]
            wr = el + [L * np.sin(ang) * (1 if err != "A5" else 0.4), L * np.cos(ang) * (1 if err != "A5" else 0.2) + (0.12 * a if err == "A5" else 0), 0]
            P[14], P[16] = el, wr
            if err == "A1": P[14, 2] += 0.2 * a; P[16, 2] += 0.3 * a
            if err == "A2": P[12, 1] -= 0.06 * a
            if err == "A3": P[7, 1] += 0.03 * a; P[8, 1] -= 0.03 * a
        elif ex_id == 6:
            depth = 0.3 * a * (0.4 if err == "S3" else 1.0)
            for j in list(range(0, 23)) + [23, 24]:
                P[j, 1] += depth
            P[25, 2] += 0.2 * a; P[26, 2] += 0.2 * a
            if err == "S1": P[25, 0] += 0.07 * a; P[26, 0] -= 0.07 * a
            if err == "S2":
                for j in range(0, 23): P[j, 0] += 0.12 * a
            if err == "S4": P[25, 2] += 0.15 * a; P[26, 2] += 0.15 * a
            if err == "S5": P[29, 1] -= 0.05 * a; P[30, 1] -= 0.05 * a
        else:
            ang = 0.7 * a
            L = 0.25
            P[14] = P[12] + [0.0, L * np.cos(ang), -L * np.sin(ang)]
            P[16] = P[14] + [0.0, L * np.cos(ang), -L * np.sin(ang)]
            if err == "E1":
                for j in range(0, 23): P[j, 2] += 0.12 * a
            if err == "E2": P[12, 1] -= 0.06 * a
            if err == "E3": P[11, 2] += 0.1 * a; P[12, 2] -= 0.1 * a
            if err == "E4": P[16, 1] -= 0.08 * a
            if err == "E5": P[14, 0] += 0.1 * a; P[16, 0] += 0.15 * a
    out += rng.normal(0, 0.004, out.shape).astype(np.float32)
    return out


def project(P3, view_deg):
    th = np.deg2rad(view_deg)
    x = P3[..., 0] * np.cos(th) + P3[..., 2] * np.sin(th)
    z = -P3[..., 0] * np.sin(th) + P3[..., 2] * np.cos(th)
    xy = np.stack([0.5 + 0.35 * x, 0.5 + 0.28 * P3[..., 1]], -1)            # normalizado
    world = np.stack([x, P3[..., 1], z], -1)
    vis = np.ones(P3.shape[:-1] + (1,), np.float32)
    return (np.concatenate([xy, z[..., None] * 0.3, vis], -1).astype(np.float64),
            np.concatenate([world, vis], -1).astype(np.float64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--persons", type=int, default=5)
    ap.add_argument("--reps", type=int, default=4, help="repetições corretas e incorretas por orientação")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    (out / "mediapipe").mkdir(parents=True, exist_ok=True)
    rows = []
    for ex_id, (ex_name, errs) in ERR.items():
        for pi in range(a.persons):
            person = f"P{pi + 1}"
            for orient in (0, 30, 60):
                vid = f"{ex_name}_{person}_o{orient}"
                frames, cursor = [np.repeat(base_pose()[None], 10, 0)], 10
                rep_no = 0
                for k in range(a.reps * 2):
                    bad = k % 2 == 1
                    code = errs[(k // 2 + pi) % len(errs)][0] if bad else None
                    n = int(rng.integers(36, 55))
                    frames.append(rep_frames(ex_id, code, n, rng))
                    rep_no += 1
                    extra = errs[(k // 2 + pi + 1) % len(errs)][0] if (bad and rng.random() < 0.1) else ""
                    rows.append([vid, ex_id, "right" if ex_id != 6 else "", person, rep_no, cursor, cursor + n - 1,
                                 orient, 5 if bad else 1, code or "", extra])
                    cursor += n
                    frames.append(np.repeat(base_pose()[None], 6, 0)); cursor += 6
                P3 = np.concatenate(frames, 0)
                d = out / "mediapipe" / f"Ex{ex_id}"
                d.mkdir(exist_ok=True)
                for cam in (1, 2, 3):
                    v2, v3 = project(P3, CAM_OFFSET[cam] - orient)
                    np.save(d / f"{vid}_cam{cam}_2d.npy", v2)
                    np.save(d / f"{vid}_cam{cam}_3d.npy", v3)
    with open(out / "Segmentation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["video_id", "exercise_id", "exercise_subtype", "person", "repetition_number", "first_frame",
                    "last_frame", "person_orientation", "correctness_score", "error_description", "additional_errors"])
        w.writerows(rows)
    with open(out / "Error_types.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["exercise_id", "exercise_name", "error_code", "error_description"])
        for ex_id, (name, errs) in ERR.items():
            for code, desc in errs:
                w.writerow([ex_id, name, code, desc])
    print(f"Dados sintéticos em {out} ({len(rows)} repetições).")


if __name__ == "__main__":
    main()
