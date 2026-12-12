"""Treina e testa no REHAB26-ViewAngles, sempre avaliando em pessoas que o modelo nunca viu.

Exemplos (depois de extrair os dados em REHAB26_DATA/):
    python scripts/rehab26_train.py --root REHAB26_DATA --run-name cnn_todas
    python scripts/rehab26_train.py --root REHAB26_DATA --model logreg --run-name baseline
    python scripts/rehab26_train.py --root REHAB26_DATA --mode frame --model mlp --run-name foto
    python scripts/rehab26_train.py --root REHAB26_DATA --max-view-angle 20 --run-name so_frontal

Por padrão faz uma validação cruzada deixando UMA PESSOA fora por vez (5 folds) e agrega as previsões.
"""
import _bootstrap  # noqa: F401
import argparse
from pathlib import Path

from keraal.training import pick_device
from rehab26.config import CAMERAS, EXERCISES
from rehab26.data import build_error_vocab, build_samples, read_segmentation
from rehab26.evaluation import format_report
from rehab26.training import run_experiment


def find(root: Path, name: str):
    """Acha o arquivo por nome; aceita variações do navegador como 'Segmentation (1).csv'."""
    direct = root / name
    if direct.exists():
        return direct
    hits = sorted(root.rglob(name))
    if not hits:
        stem, dot, ext = name.rpartition(".")
        hits = sorted(root.rglob(f"{stem}*.{ext}"))
    return hits[0] if hits else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="REHAB26_DATA", help="pasta com Segmentation.csv e os .npy (em qualquer subpasta)")
    ap.add_argument("--csv", help="caminho do Segmentation.csv (padrão: procura em --root)")
    ap.add_argument("--error-types", help="caminho do Error_types.csv (opcional; só dá nomes aos códigos)")
    ap.add_argument("--source", choices=["2d", "3d"], default="2d", help="arquivos *_2d.npy ou *_3d.npy")
    ap.add_argument("--aspect", type=float, default=0.5625,
                    help="largura/altura do vídeo, só para --source 2d com coordenadas normalizadas")
    ap.add_argument("--cams", type=int, nargs="+", default=list(CAMERAS), choices=list(CAMERAS))
    ap.add_argument("--max-view-angle", type=float, default=None,
                    help="usa só amostras com |ângulo de vista| <= este valor (ex.: 20 = quase de frente)")
    ap.add_argument("--exercises", nargs="+", default=None, choices=EXERCISES)
    ap.add_argument("--model", default="cnn1d", choices=["cnn1d", "lstm", "mlp", "logreg"])
    ap.add_argument("--mode", default="seq", choices=["seq", "frame"],
                    help="seq: repetição inteira reamostrada; frame: só o quadro de pico (a 'foto'; use com mlp/logreg)")
    ap.add_argument("--folds", default="all", help="'all' ou o nº de folds a rodar (ex.: 1 para um teste rápido)")
    ap.add_argument("--test-person", help="roda um único fold com esta pessoa no teste")
    ap.add_argument("--val-person", help="pessoa da validação do fold único")
    ap.add_argument("--thr-mode", default="fixed", choices=["fixed", "exercise", "global"],
                    help="fixed: limiar 0,5 (padrão); exercise: um limiar por exercício, escolhido na validação; "
                         "global: um limiar único escolhido na validação (comportamento antigo)")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--run-name", default="rehab26")
    a = ap.parse_args()

    if a.mode == "frame" and a.model in ("cnn1d", "lstm"):
        raise SystemExit("--mode frame tem um único quadro: use --model mlp ou logreg.")
    root = Path(a.root)
    csv_path = Path(a.csv) if a.csv else find(root, "Segmentation.csv")
    if not csv_path or not csv_path.exists():
        raise SystemExit(f"Segmentation.csv não encontrado em {root}. Baixe-o do Zenodo (registro 23018128).")
    et = Path(a.error_types) if a.error_types else find(root, "Error_types.csv")

    rows, skipped = read_segmentation(csv_path)
    print(f"{len(rows)} repetições lidas de {csv_path.name} | ignoradas: {skipped}")
    if not rows:
        raise SystemExit("Nenhuma repetição utilizável: confira o separador e os nomes das colunas do CSV.")
    vocab, names = build_error_vocab(rows, et)
    n_inc = sum(r.inc for r in rows)
    print(f"incorretas: {n_inc} | corretas: {len(rows) - n_inc} | códigos de erro: {len(vocab)} | pessoas: {sorted({r.person for r in rows})}")
    for k in vocab:
        print(f"   {k}: {names.get(k, '')}")

    samples = build_samples(root, rows, vocab, source=a.source, cams=tuple(a.cams), aspect=a.aspect,
                            max_view_angle=a.max_view_angle, exercises=a.exercises)
    if not samples:
        raise SystemExit("Nenhuma amostra montada: o zip dos esqueletos foi extraído sob --root?")
    device = pick_device(a.device)
    print(f"modelo {a.model} | modo {a.mode} | dispositivo {device}")

    out_dir = Path(a.runs_dir) / f"rehab26_{a.run_name}"
    res, _ = run_experiment(
        samples, vocab, model_name=a.model, mode=a.mode, folds=a.folds, test_person=a.test_person,
        val_person=a.val_person, out_dir=out_dir, device=device, args=vars(a), seq_len=a.seq_len,
        epochs=a.epochs, batch=a.batch, lr=a.lr, patience=a.patience, seed=a.seed, thr_mode=a.thr_mode)
    print("\n" + format_report(res))
    print(f"\nSalvo em: {out_dir}  (metrics.json, predictions.npz, model_last_fold.pt)")
    print("Limiar escolhido na validação de cada fold; a pessoa de teste nunca entra no treino nem na validação.")


if __name__ == "__main__":
    main()
