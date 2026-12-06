"""Passo 1: varre a pasta do dataset e cria o manifest.csv (uma linha por gravação).

Uso:
    python scripts/build_manifest.py --root D:/KeraalDataset --out manifest.csv

Leia o relatório impresso: ele mostra o que foi casado e o que NÃO foi.
"""
import _bootstrap  # noqa: F401
import argparse

from keraal.manifest import build_manifest, summarize


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="pasta raiz do dataset KERAAL (a que contém group1A, group3, ...)")
    ap.add_argument("--out", default="manifest.csv")
    ap.add_argument("--annotator", default="A", choices=["A", "B"], help="anotador preferido para os grupos 1A/2A")
    a = ap.parse_args()

    rep = build_manifest(a.root, a.out, a.annotator)
    rows = rep.pop("rows")
    print(f"\n{rep['n_rows']} gravações com BlazePose encontradas -> {a.out}\n")
    print(summarize(rows))
    if rep["label_tokens_g3"]:
        print("\nCódigos de rótulo vistos no nome dos arquivos do grupo 3 (confira se a heurística está certa):")
        for tok, n in rep["label_tokens_g3"].most_common():
            print(f"  {tok!r}: {n}")
        print("  Regra atual: 'C'/'Correct' = correta; 'E<n>'/'Error<n>' = incorreta; o resto fica sem rótulo.")
        print("  Para outros códigos, crie label_map.json na raiz do dataset (veja o README).")
    if rep["bad_names"]:
        print(f"\nATENÇÃO: {len(rep['bad_names'])} arquivo(s) sem exercício/grupo reconhecido, ex.: {rep['bad_names'][:3]}")
    if rep["unmatched_annotations"]:
        print(f"\nATENÇÃO: {len(rep['unmatched_annotations'])} anotação(ões) sem gravação correspondente, ex.: {rep['unmatched_annotations'][:3]}")
    unl = sum(1 for r in rows if r["inc"] < 0 and r["group"] in ("1A", "2A"))
    if unl:
        print(f"\nATENÇÃO: {unl} gravação(ões) dos grupos 1A/2A ficaram sem anotação casada. "
              "Confira os nomes em annotatorA/ e blazepose/ ou edite o manifest.csv.")


if __name__ == "__main__":
    main()
