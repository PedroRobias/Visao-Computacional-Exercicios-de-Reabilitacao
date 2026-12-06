"""Passo 3: feedback ao vivo pela webcam do notebook (ou em vídeo gravado / replay de JSON).

Webcam:
    python scripts/live.py --run runs/cnn_sujeito --exercise CTK
Vídeo gravado:
    python scripts/live.py --run runs/cnn_sujeito --exercise CTK --video meu_video.mp4
Sem câmera nem MediaPipe (reproduz keypoints do KERAAL, bom para testar):
    python scripts/live.py --run runs/cnn_sujeito --exercise CTK --replay samples/G3-BP-CTK-P1T1-Unknown-C-0.json --replay-aspect 1.7647

Teclas: 1/2/3 = exercício (CTK/ELK/RTK) | v = vídeo de exemplo | r = reiniciar | m = espelhar a imagem | q ou ESC = sair

Para MOSTRAR o esqueleto o programa desenha por cima da imagem; nada é gravado a menos que você use
--save ou --log. Os textos na tela não têm acentos porque a fonte do OpenCV não os suporta.
"""
import _bootstrap  # noqa: F401
import argparse
import csv
import sys
import time

import cv2
import numpy as np

from keraal.config import BODY_PARTS, EXERCISES
from keraal.live_engine import LiveCoach
from keraal.skeleton import load_blazepose_json

GREEN, RED, ORANGE, GRAY, WHITE = (0, 200, 0), (0, 0, 255), (0, 140, 255), (150, 150, 150), (255, 255, 255)
EDGES = {
    "LeftArm": [(11, 13), (13, 15)],
    "RightArm": [(12, 14), (14, 16)],
    "Spine": [(11, 12), (11, 23), (12, 24), (23, 24)],
    "legs": [(23, 25), (25, 27), (24, 26), (26, 28)],
}


def draw_skeleton(img, lms, fb):
    h, w = img.shape[:2]
    pts = {i: (int(lms[i, 0] * w), int(lms[i, 1] * h)) for i in range(33)}
    for part, edges in EDGES.items():
        if part in fb.parts_net:
            col, th = RED, 5
        elif part in fb.parts_ref:
            col, th = ORANGE, 4
        elif part == "legs":
            col, th = GRAY, 2
        else:
            col, th = GREEN, 3
        for a, b in edges:
            cv2.line(img, pts[a], pts[b], col, th, cv2.LINE_AA)
    for i in (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
        cv2.circle(img, pts[i], 4, WHITE, -1, cv2.LINE_AA)


def text(img, s, org, scale=0.6, col=WHITE, th=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def draw_panel(img, coach, fb, pose_ms, fps):
    h, w = img.shape[:2]
    text(img, f"Exercicio [1-3]: {coach.exercise}", (10, 24))
    if fb.ready and not fb.idle:
        bar_w = int(min(1.0, fb.p_inc) * 160)
        cv2.rectangle(img, (10, 36), (170, 50), (60, 60, 60), -1)
        cv2.rectangle(img, (10, 36), (10 + bar_w, 50), RED if fb.alert else GREEN, -1)
        cv2.line(img, (10 + int(coach.thr_inc * 160), 33), (10 + int(coach.thr_inc * 160), 53), WHITE, 1)
        text(img, f"p(incorreto)={fb.p_inc:.2f}", (180, 48), 0.5)
        if fb.ratios:
            text(img, "DTW: " + "  ".join(f"{k[:5]} {v:.1f}" for k, v in fb.ratios.items() if v == v), (10, 72), 0.5,
                 ORANGE if fb.ref_alert else WHITE)
        text(img, f"pose {pose_ms:.0f} ms | modelo {fb.latency_ms:.0f} ms | {fps:.0f} fps", (10, h - 40), 0.5)
    col = GRAY if fb.idle else (RED if fb.alert else (ORANGE if fb.ref_alert else GREEN))
    text(img, "[v] video de exemplo  [1-3] exercicio  [r] reinicia  [m] espelha  [q] sai", (10, h - 62), 0.45)
    if fb.ready:
        text(img, f"movimento {fb.activity:.3f}", (10, h - 84), 0.45, GRAY if fb.idle else WHITE)
    text(img, fb.message, (10, h - 14), 0.7, col, 2)


def play_example(examples, exercise, root):
    """Abre o vídeo de exemplo do exercício numa janela própria (q/ESC/v fecha)."""
    import json
    from pathlib import Path
    try:
        info = json.loads(Path(examples).read_text(encoding="utf-8"))[exercise]
        path = Path(root) / info["video"]
    except Exception:
        print("Sem vídeo de exemplo: rode  python scripts/pick_examples.py --manifest manifest.csv --root KERAAL_DATA")
        return
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        print(f"Não consegui abrir {path}")
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    while True:
        ok, fr = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)           # repete
            continue
        text(fr, f"Exemplo {exercise} (q fecha)", (8, 22), 0.6)
        cv2.imshow("Exemplo", fr)
        if cv2.waitKey(int(1000 / fps)) & 0xFF in (27, ord("q"), ord("v")):
            break
    cap.release()
    cv2.destroyWindow("Exemplo")


def frames_from_json(path, aspect, width=640):
    arr = load_blazepose_json(path)
    h = int(round(width / aspect))
    for t in range(len(arr)):
        yield np.zeros((h, width, 3), np.uint8), arr[t], 1.0, t * 1000.0 / 30.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=None, help="pasta de UM treino para todos os exercícios; "
                    "se omitido, usa um modelo por exercício: <runs-dir>/<prefixo><EXERCÍCIO> (ex.: runs/final_CTK)")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--prefix", default="final_", help="prefixo das pastas por exercício (minúsculas: final_ctk)")
    ap.add_argument("--exercise", default=None, choices=EXERCISES, help="se omitido, pergunta no terminal")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", default=None)
    ap.add_argument("--replay", default=None, help="JSON de BlazePose do KERAAL (sem câmera)")
    ap.add_argument("--replay-aspect", type=float, default=4 / 3, help="largura/altura do vídeo original do JSON")
    ap.add_argument("--pose-model", default=None, help="arquivo .task do MediaPipe (versões novas)")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--hop", type=int, default=6, help="avalia a cada N frames")
    ap.add_argument("--smooth", type=float, default=0.6, help="suavização (0 = nenhuma; maior = mais estável e mais lento)")
    ap.add_argument("--patience", type=int, default=2, help="avaliações seguidas acima do limiar para disparar o alerta")
    ap.add_argument("--thr", type=float, default=None, help="limiar de alerta (padrão: o escolhido na validação)")
    ap.add_argument("--idle-thr", type=float, default=0.04,
                    help="abaixo deste nível de movimento a pessoa é considerada parada (sem alerta nem 'OK')")
    ap.add_argument("--no-example", action="store_true", help="não abre o vídeo de exemplo ao escolher o exercício")
    ap.add_argument("--no-ref", action="store_true", help="desliga o método de referência (DTW)")
    ap.add_argument("--no-mirror", action="store_true")
    ap.add_argument("--headless", action="store_true", help="sem janela; imprime o feedback no terminal")
    ap.add_argument("--max-seconds", type=float, default=0)
    ap.add_argument("--save", default=None, help="grava o vídeo com a interface em .mp4")
    ap.add_argument("--log", default=None, help="salva um CSV com nota, razões DTW e latência")
    ap.add_argument("--examples", default="examples.json", help="gerado por scripts/pick_examples.py")
    ap.add_argument("--data-root", default="KERAAL_DATA")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    from pathlib import Path
    if a.exercise is None:
        if a.headless or a.replay:
            a.exercise = "CTK"
        else:
            print("Qual exercício você vai fazer?  1 = CTK   2 = ELK   3 = RTK")
            while True:
                k = input("Digite 1, 2 ou 3: ").strip()
                if k in ("1", "2", "3"):
                    a.exercise = EXERCISES[int(k) - 1]
                    break
    if a.run:
        run_arg = a.run
        if not (Path(a.run) / "model.pt").exists():
            raise SystemExit(f"Não achei {Path(a.run) / 'model.pt'}. Rode scripts/train.py primeiro e use --run runs/<run-name>.")
    else:
        run_arg = {e: Path(a.runs_dir) / f"{a.prefix}{e.lower()}" for e in EXERCISES}
        miss = [str(p) for e, p in run_arg.items() if e == a.exercise and not (p / "model.pt").exists()]
        if miss:
            raise SystemExit(f"Não achei o modelo do exercício {a.exercise} em {miss[0]}. Treine com:\n"
                             f"  python scripts/train.py --manifest manifest.csv --root KERAAL_DATA --run-name {a.prefix}{a.exercise.lower()} --exercises {a.exercise}")
    coach = LiveCoach(run_arg, a.exercise, hop=a.hop, smooth=a.smooth, patience=a.patience, device=a.device,
                      use_reference=not a.no_ref, thr_inc=a.thr, idle_thr=a.idle_thr)
    if not a.headless and not a.replay and not a.no_example:
        print("Abrindo o video de exemplo (feche com q) ...")
        play_example(a.examples, coach.exercise, a.data_root)
    backend = cap = None
    if a.replay:
        source = frames_from_json(a.replay, a.replay_aspect)
        aspect_fixed = a.replay_aspect
    else:
        from keraal.pose_backend import PoseBackend

        backend = PoseBackend(a.pose_model)
        if a.video:
            cap = cv2.VideoCapture(a.video)
        else:
            cap = cv2.VideoCapture(a.camera, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(a.camera)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
        if not cap.isOpened():
            raise SystemExit("Não consegui abrir a câmera/vídeo. Tente --camera 1 ou feche outros programas que a usam.")
        aspect_fixed = None
        fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0

        def gen():
            i, t0 = 0, time.time()
            while True:
                ok, frame = cap.read()
                if not ok:
                    return
                t_ms = i * 1000.0 / fps_src if a.video else (time.time() - t0) * 1000.0
                i += 1
                t1 = time.perf_counter()
                lms, vis = backend.process(frame, t_ms)
                gen.pose_ms = (time.perf_counter() - t1) * 1000.0
                yield frame, lms, vis, t_ms
        gen.pose_ms = 0.0
        source = gen()

    writer = None
    log_f = log_w = None
    if a.log:
        log_f = open(a.log, "w", newline="", encoding="utf-8")
        log_w = csv.writer(log_f)
        log_w.writerow(["t_s", "exercise", "p_inc", "alert", "parts_net", "ratio_LeftArm", "ratio_RightArm",
                        "ratio_Spine", "model_ms", "pose_ms"])
    mirror = not a.no_mirror
    t_start, last_t, fps = time.time(), time.time(), 0.0
    try:
        for frame, lms, vis, t_ms in source:
            h, w = frame.shape[:2]
            pose_ms = getattr(gen, "pose_ms", 0.0) if cap is not None else 0.0
            fb_new = coach.push(lms, aspect_fixed or w / h, vis)
            fb = coach.last
            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - last_t, 1e-6) if fps else 1.0 / max(now - last_t, 1e-6)
            last_t = now
            if fb_new is not None and fb_new.ready:
                if a.headless:
                    r = " ".join(f"{k[:1]}={v:.2f}" for k, v in fb_new.ratios.items())
                    print(f"t={t_ms / 1000:6.2f}s p_inc={fb_new.p_inc:.2f} alerta={int(fb_new.alert)} "
                          f"{fb_new.message} | DTW {r} | modelo {fb_new.latency_ms:.1f} ms")
                if log_w:
                    rt = fb_new.ratios
                    log_w.writerow([f"{t_ms / 1000:.3f}", coach.exercise, f"{fb_new.p_inc:.4f}", int(fb_new.alert),
                                    "+".join(fb_new.parts_net), *[f"{rt.get(p, float('nan')):.3f}" for p in BODY_PARTS],
                                    f"{fb_new.latency_ms:.2f}", f"{pose_ms:.2f}"])
            if not a.headless or a.save:
                canvas = frame.copy()
                if lms is not None:
                    draw_skeleton(canvas, lms, fb)
                if mirror and not a.replay:
                    canvas = cv2.flip(canvas, 1)
                draw_panel(canvas, coach, fb, pose_ms, fps)
                if a.save:
                    if writer is None:
                        writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (canvas.shape[1], canvas.shape[0]))
                    writer.write(canvas)
                if not a.headless:
                    cv2.imshow("KERAAL Coach", canvas)
                    k = cv2.waitKey(1) & 0xFF
                    if k in (27, ord("q")):
                        break
                    if k in (ord("1"), ord("2"), ord("3")):
                        try:
                            coach.set_exercise(EXERCISES[k - ord("1")])
                            if not a.no_example:
                                play_example(a.examples, coach.exercise, a.data_root)
                        except FileNotFoundError as e:
                            print(e)
                    elif k == ord("v"):
                        play_example(a.examples, coach.exercise, a.data_root)
                    elif k == ord("r"):
                        coach.reset()
                    elif k == ord("m"):
                        mirror = not mirror
                if a.replay and not a.headless:
                    time.sleep(1 / 30)
            if a.max_seconds and time.time() - t_start > a.max_seconds:
                break
    finally:
        if cap is not None:
            cap.release()
        if backend is not None:
            backend.close()
        if writer is not None:
            writer.release()
        if log_f:
            log_f.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
