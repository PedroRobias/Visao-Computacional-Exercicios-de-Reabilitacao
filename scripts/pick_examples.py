"""Escolhe um vídeo de exemplo por exercício (execução marcada como "Correct" por AMBOS os anotadores).

    python scripts/pick_examples.py --manifest manifest.csv --root KERAAL_DATA
Gera examples.json, que o live.py usa: tecla 'v' abre o vídeo de exemplo do exercício atual.
Critério: avaliação global "Correct" nos dois anotadores; prefere o grupo 2A (adultos saudáveis, execução
mais limpa), depois 1A; entre as candidatas, a de duração mais próxima da mediana (nem curta, nem longa).
"""
import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import numpy as np

from keraal.annotations import parse_anvil
from keraal.config import EXERCISES
from keraal.manifest import read_manifest


def video_path(root: Path, json_rel: str):
    p = Path(json_rel)                                   # group2A/blazepose/G2A-BP-CTK-S1-Brest-029.json
    vid = p.parent.parent / "videos" / p.name.replace("-BP-", "-Anon-").replace(".json", ".mp4")
    return vid if (root / vid).exists() else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="manifest.csv")
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="examples.json")
    a = ap.parse_args()
    root = Path(a.root)
    rows = read_manifest(a.manifest)
    res = {}
    for ex in EXERCISES:
        for grp in ("2A", "1A"):
            cands = []
            for r in rows:
                if r["exercise"] != ex or r["group"] != grp or r["inc"] != 0 or not r.get("ann_path"):
                    continue
                other = (root / r["ann_path"].replace("annotatorA", "annotatorB"))
                try:
                    if other.exists() and (parse_anvil(other)["evaluation"] or "").lower() != "correct":
                        continue                            # o outro anotador não considerou correta
                except Exception:
                    pass
                v = video_path(root, r["path"])
                if v is not None:
                    cands.append((float(r.get("duration_s") or 0), str(v).replace("\\", "/"), r["id"]))
            if cands:
                med = np.median([c[0] for c in cands])
                best = min(cands, key=lambda c: abs(c[0] - med))
                res[ex] = {"video": best[1], "id": best[2], "group": grp, "candidatas": len(cands)}
                print(f"{ex}: {best[1]}  (grupo {grp}, {len(cands)} candidatas)")
                break
        else:
            print(f"{ex}: nenhum vídeo de exemplo encontrado")
    Path(a.out).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Salvo em {a.out}")


if __name__ == "__main__":
    main()
