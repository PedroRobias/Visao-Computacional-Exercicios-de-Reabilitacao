"""Teste rápido de instalação (~1-3 min, CPU). Usa dados SINTÉTICOS: as métricas não significam nada.

    python scripts/smoke_test.py
Se terminar com "TUDO OK", o código roda na sua máquina. Depois use o dataset real.
"""
import _bootstrap  # noqa: F401
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(*args):
    print("\n$", " ".join(str(a) for a in args))
    r = subprocess.run([PY, *map(str, args)], cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit(f"FALHOU: {args[0]}")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        demo, runs = Path(tmp) / "demo", Path(tmp) / "runs"
        run("scripts/make_demo_data.py", "--out", demo)
        run("scripts/build_manifest.py", "--root", demo, "--out", demo / "manifest.csv")
        run("scripts/train.py", "--manifest", demo / "manifest.csv", "--root", demo, "--runs-dir", runs,
            "--run-name", "t", "--epochs", 2)
        run("scripts/evaluate.py", "--run", runs / "t", "--manifest", demo / "manifest.csv", "--root", demo, "--groups", "1A")
        run("scripts/live.py", "--run", runs / "t", "--exercise", "CTK", "--replay",
            "samples/G3-BP-CTK-P1T1-Unknown-C-0.json", "--replay-aspect", "1.7647", "--headless", "--max-seconds", 20)
    print("\nTUDO OK (dados sintéticos: ignore as métricas).")


if __name__ == "__main__":
    main()
