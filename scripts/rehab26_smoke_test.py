"""Teste rápido do pipeline REHAB26 com dados SINTÉTICOS (as métricas não significam nada).

    python scripts/rehab26_smoke_test.py
Termina com "TUDO OK (REHAB26)" se leitura, treino, avaliação e baselines rodam na sua máquina.
Não toca no pipeline do KERAAL.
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
        run("scripts/rehab26_make_demo_data.py", "--out", demo)
        run("scripts/rehab26_inspect.py", "--root", demo)
        base = ["scripts/rehab26_train.py", "--root", demo, "--runs-dir", runs]
        run(*base, "--run-name", "cnn", "--model", "cnn1d", "--epochs", 3, "--folds", 2)
        run(*base, "--run-name", "lstm", "--model", "lstm", "--epochs", 2, "--folds", 1)
        run(*base, "--run-name", "logreg", "--model", "logreg", "--folds", 2)
        run(*base, "--run-name", "foto", "--model", "mlp", "--mode", "frame", "--epochs", 5, "--folds", 2)
        run(*base, "--run-name", "frontal", "--model", "cnn1d", "--epochs", 2, "--folds", 1, "--max-view-angle", 20,
            "--cams", 1, 2, "--source", "3d", "--exercises", "SQT", "ABD")
        run(*base, "--run-name", "unico", "--model", "logreg", "--test-person", "P2")
    print("\nTUDO OK (REHAB26) — dados sintéticos: ignore as métricas.")


if __name__ == "__main__":
    main()
