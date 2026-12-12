"""Rotina da trilha YOLO-pose: YOLO-pose nos vídeos -> tabela -> avaliação, e a comparação com o MediaPipe
nas MESMAS amostras. Tudo em um comando, da raiz do projeto e com o .venv ativo:

    python scripts/rehab26_yolo_rotina.py                      # cam3, 1 a cada 4 quadros (rápido)
    python scripts/rehab26_yolo_rotina.py --stride 2 --cams 1 2 3   # versão completa (bem mais lenta)
    python scripts/rehab26_yolo_rotina.py --dry-run            # só mostra os comandos

O YOLO-pose pula vídeos já processados: pode interromper (Ctrl+C) e rodar de novo que ele continua.
Tudo o que aparece na tela também é salvo em runs/yolo/rotina_<câmeras>_s<stride>.txt
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
PY = sys.executable


def run(cmd, log, dry):
    linha = "$ " + " ".join(cmd)
    print("\n" + linha, flush=True)
    log.write("\n" + linha + "\n")
    if dry:
        return
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    t0 = time.time()
    p = subprocess.Popen(cmd, cwd=RAIZ, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for raw in iter(p.stdout.readline, b""):
        txt = raw.decode("utf-8", errors="replace")
        sys.stdout.write(txt)
        sys.stdout.flush()
        log.write(txt)
        log.flush()
    code = p.wait()
    msg = f"[{time.time() - t0:.0f} s, código {code}]"
    print(msg, flush=True)
    log.write(msg + "\n")
    if code != 0:
        sys.exit(f"FALHOU: {' '.join(cmd)}")


def titulo(texto, log):
    s = "\n" + "=" * 100 + f"\n{texto}\n" + "=" * 100
    print(s, flush=True)
    log.write(s + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="REHAB26_DATA")
    ap.add_argument("--stride", type=int, default=4, help="1 a cada N quadros (padrão 4)")
    ap.add_argument("--cams", type=int, nargs="+", default=[3], choices=[1, 2, 3])
    ap.add_argument("--device", default=None, help="ex.: 0 para a GPU (padrão: automático)")
    ap.add_argument("--limit", type=int, help="processa só N vídeos/câmeras (teste de tempo)")
    ap.add_argument("--skip-pose", action="store_true", help="pula o YOLO-pose (já rodado)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    tag = "cam" + "".join(map(str, a.cams)) + f"_s{a.stride}"
    out_dir = RAIZ / "runs" / "yolo"
    out_dir.mkdir(parents=True, exist_ok=True)
    t_yolo = f"runs/yolo/t_coco_yolo_{tag}.npz"
    t_mp = "runs/yolo/t_coco_mp.npz"
    cams = [str(c) for c in a.cams]
    S = lambda n: str(RAIZ / "scripts" / n)

    with open(out_dir / f"rotina_{tag}.txt", "w", encoding="utf-8") as log:
        t0 = time.time()
        if not a.skip_pose:
            titulo(f"1/4  YOLO-pose nos vídeos (câmeras {a.cams}, 1 a cada {a.stride} quadros)", log)
            cmd = [PY, S("rehab26_yolo_pose.py"), "--root", a.root, "--videos", f"{a.root}/videos",
                   "--out", f"{a.root}/yolo_pose", "--stride", str(a.stride), "--cams", *cams]
            if a.device is not None:
                cmd += ["--device", a.device]
            if a.limit:
                cmd += ["--limit", str(a.limit)]
            run(cmd, log, a.dry_run)

        titulo("2/4  Tabelas de características", log)
        run([PY, S("rehab26_yolo_tables.py"), "--kind", "coco-yolo", "--root", a.root,
             "--yolo-dir", f"{a.root}/yolo_pose", "--cams", *cams, "--out", t_yolo], log, a.dry_run)
        if a.dry_run or not (RAIZ / t_mp).exists():
            run([PY, S("rehab26_yolo_tables.py"), "--kind", "coco-mediapipe", "--root", a.root, "--out", t_mp],
                log, a.dry_run)

        titulo("3/4  Avaliação do YOLO-pose (17 pontos COCO vindos do YOLO)", log)
        run([PY, S("rehab26_yolo_eval.py"), "--table", t_yolo, "--K", "1", "3"], log, a.dry_run)
        run([PY, S("rehab26_yolo_eval.py"), "--table", t_yolo, "--no-cal"], log, a.dry_run)

        titulo("4/4  Controle: os MESMOS 17 pontos vindos do MediaPipe, nas mesmas amostras", log)
        run([PY, S("rehab26_yolo_eval.py"), "--table", t_mp, "--only-keys-of", t_yolo, "--K", "1", "3"],
            log, a.dry_run)
        run([PY, S("rehab26_yolo_eval.py"), "--table", t_mp, "--only-keys-of", t_yolo, "--no-cal"],
            log, a.dry_run)

        fim = f"\nPronto em {(time.time() - t0) / 60:.1f} min. Resultado salvo em runs/yolo/rotina_{tag}.txt"
        print(fim)
        log.write(fim + "\n")


if __name__ == "__main__":
    main()
