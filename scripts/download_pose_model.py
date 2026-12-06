"""Baixa o modelo de pose do MediaPipe (necessário nas versões novas do MediaPipe).

Uso:
    python scripts/download_pose_model.py            # versão "full" (recomendada)
    python scripts/download_pose_model.py --variant lite   # mais rápida, menos precisa

Se o download falhar, baixe o arquivo "pose_landmarker_full.task" pela página oficial do MediaPipe
(Pose Landmarker) e coloque na pasta models/ deste projeto.
"""
import _bootstrap  # noqa: F401
import argparse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
       "pose_landmarker_{v}/float16/latest/pose_landmarker_{v}.task")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="full", choices=["lite", "full", "heavy"])
    a = ap.parse_args()
    dest = ROOT / "models" / f"pose_landmarker_{a.variant}.task"
    dest.parent.mkdir(exist_ok=True)
    url = URL.format(v=a.variant)
    print(f"Baixando {url}\n -> {dest}")
    urllib.request.urlretrieve(url, dest)
    print(f"OK ({dest.stat().st_size / 1e6:.1f} MB)")
    if a.variant != "full":
        print(f"Use:  python scripts/live.py ... --pose-model {dest}")


if __name__ == "__main__":
    main()
