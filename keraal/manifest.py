"""Varre a pasta do dataset KERAAL e gera um manifest.csv (uma linha por gravação).

Como não dá para garantir o nome exato de cada arquivo em todas as versões do dataset, a leitura é
tolerante (aceita '-' ou '_' como separador, maiúsculas/minúsculas, subpastas por exercício) e gera
um relatório do que NÃO conseguiu casar. Se algo vier errado, edite o manifest.csv à mão.
"""
from __future__ import annotations

import csv
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

from .annotations import labels_from_annotation, parse_anvil
from .config import ASPECT_BY_GROUP, DEFAULT_ASPECT, EXERCISES

EXERCISE_ALIASES = {
    "ctk": "CTK", "cachetete": "CTK", "cache_tete": "CTK",
    "elk": "ELK", "etirementlateraux": "ELK", "etirementlateral": "ELK",
    "rtk": "RTK", "rotationtronc": "RTK", "rotationtronc ": "RTK",
}
MODALITY_TOKENS = {"bp", "op", "ap", "kinect", "vicon", "blazepose", "openpose", "alphapose", "video", "videos", "vid"}
GROUP_DIR_RE = re.compile(r"group[\s_-]*([123])\s*([ab])?", re.I)
GROUP_TOKEN_RE = re.compile(r"^g?([123])([ab])?$", re.I)
PARTICIPANT_RE = re.compile(r"^(p\d+)(t\d*)?$", re.I)

MANIFEST_COLUMNS = [
    "id", "group", "exercise", "subject", "recording", "path", "annotator", "ann_path",
    "evaluation", "error_type", "inc", "bp_left", "bp_right", "bp_spine", "spans_json",
    "label_source", "label_tokens", "aspect", "duration_s",
]


def _tokens(path: Path) -> list[str]:
    return [t for t in re.split(r"[-_]", path.stem) if t]


def _detect_exercise(path: Path, tokens: list[str]) -> str:
    for t in tokens:
        if t.upper() in EXERCISES:
            return t.upper()
        if t.lower() in EXERCISE_ALIASES:
            return EXERCISE_ALIASES[t.lower()]
    for part in reversed(path.parts[:-1]):
        if part.upper() in EXERCISES:
            return part.upper()
        if part.lower() in EXERCISE_ALIASES:
            return EXERCISE_ALIASES[part.lower()]
    return ""


def _detect_group(path: Path, tokens: list[str]) -> str:
    for part in reversed(path.parts[:-1]):
        m = GROUP_DIR_RE.search(part)
        if m:
            return (m.group(1) + (m.group(2) or "")).upper()
    for t in tokens:
        m = GROUP_TOKEN_RE.match(t)
        if m:
            return (m.group(1) + (m.group(2) or "")).upper()
    return "?"


def parse_name(path: Path) -> dict:
    """Extrai grupo, exercício, sujeito e id da gravação a partir do caminho/nome do arquivo."""
    tokens = _tokens(path)
    exercise = _detect_exercise(path, tokens)
    group = _detect_group(path, tokens)
    subject = ""
    label_tokens: list[str] = []
    ex_pos = next((i for i, t in enumerate(tokens) if t.upper() in EXERCISES or t.lower() in EXERCISE_ALIASES), -1)
    recording = tokens[-1] if tokens and re.fullmatch(r"\d+", tokens[-1]) else ""
    if group == "3":
        for i, t in enumerate(tokens):
            m = PARTICIPANT_RE.match(t)
            if m and i > ex_pos:
                subject = m.group(1).upper()
                label_tokens = tokens[i + 1 : (len(tokens) - 1 if recording else len(tokens))]
                break
    if not subject and ex_pos >= 0 and ex_pos + 1 < len(tokens):
        subject = tokens[ex_pos + 1].upper()
    core = [t.lower() for t in tokens if t.lower() not in MODALITY_TOKENS and not GROUP_TOKEN_RE.match(t)]
    return {
        "group": group, "exercise": exercise, "subject": subject, "recording": recording,
        "label_tokens": label_tokens, "norm_stem": "-".join(core),
    }


def _walk_dirs(root: Path, wanted_lower: str):
    for dirpath, dirnames, _ in os.walk(root):
        for d in dirnames:
            if d.lower() == wanted_lower:
                yield Path(dirpath) / d


def _annotator_dirs(root: Path):
    for dirpath, dirnames, _ in os.walk(root):
        for d in dirnames:
            m = re.fullmatch(r"annotator[\s_-]*([a-z])", d, re.I)
            if m:
                yield Path(dirpath) / d, m.group(1).upper()


def load_label_map(root: Path) -> dict:
    p = root / "label_map.json"
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def label_from_g3_tokens(tokens: list[str], label_map: dict) -> dict:
    """Heurística para o grupo 3 (erros simulados), onde o rótulo está no nome do arquivo.

    Ajuste com um label_map.json na raiz do dataset se os códigos forem diferentes:
    {"correct": ["C"], "bodypart_by_token": {"B1": "LeftArm", "B2": "RightArm", "B3": "Spine"}}
    """
    correct = {t.lower() for t in label_map.get("correct", ["c", "correct"])}
    bp_by_tok = {k.lower(): v for k, v in label_map.get("bodypart_by_token", {}).items()}
    toks = [t for t in tokens if t.lower() != "unknown"]
    low = [t.lower() for t in toks]
    if any(t in correct for t in low):
        return {"inc": 0, "bp": [0, 0, 0], "error_type": ""}
    err = next((t for t in toks if re.match(r"^(e|error)\d", t, re.I)), None)
    if err:
        from .annotations import bodypart_vector

        bps = [bp_by_tok[t] for t in low if t in bp_by_tok]
        vec = bodypart_vector(*bps) if bps else None
        return {"inc": 1, "bp": vec if vec is not None else [-1, -1, -1], "error_type": err}
    return {"inc": -1, "bp": [-1, -1, -1], "error_type": ""}


def build_manifest(root: str | Path, out_csv: str | Path, annotator: str = "A") -> dict:
    root = Path(root)
    label_map = load_label_map(root)

    # 1) índice das anotações
    ann_index: dict[tuple, dict[str, Path]] = defaultdict(dict)
    ann_by_stem: dict[tuple, dict[str, Path]] = defaultdict(dict)
    for adir, ann_id in _annotator_dirs(root):
        for f in list(adir.rglob("*.anvil")) + list(adir.rglob("*.xml")):
            info = parse_name(f.relative_to(root))
            key = (info["group"], info["exercise"], info["subject"], info["recording"])
            ann_index[key][ann_id] = f
            ann_by_stem[(info["group"], info["exercise"], info["norm_stem"])][ann_id] = f

    # 2) gravações com BlazePose
    rows: list[dict] = []
    report = {"unmatched_annotations": [], "bad_names": [], "label_tokens_g3": Counter()}
    used_ann: set[Path] = set()
    bp_files = []
    for bdir in _walk_dirs(root, "blazepose"):
        bp_files += sorted(bdir.rglob("*.json"))
    for f in bp_files:
        rel = f.relative_to(root)
        info = parse_name(rel)
        if not info["exercise"] or info["group"] == "?":
            report["bad_names"].append(str(rel))
        row = {c: "" for c in MANIFEST_COLUMNS}
        row.update(
            id=f"{info['group']}_{info['exercise']}_{info['subject']}_{info['recording']}_{f.stem}",
            group=info["group"], exercise=info["exercise"], subject=info["subject"],
            recording=info["recording"], path=str(rel).replace("\\", "/"),
            aspect=ASPECT_BY_GROUP.get(info["group"], DEFAULT_ASPECT),
            inc=-1, bp_left=-1, bp_right=-1, bp_spine=-1, spans_json="[]", label_source="none",
            label_tokens="-".join(info["label_tokens"]),
        )
        if info["group"] == "3":
            report["label_tokens_g3"].update(info["label_tokens"])
            lab = label_from_g3_tokens(info["label_tokens"], label_map)
            row.update(inc=lab["inc"], error_type=lab["error_type"], label_source="filename_g3",
                       bp_left=lab["bp"][0], bp_right=lab["bp"][1], bp_spine=lab["bp"][2])
        else:
            key = (info["group"], info["exercise"], info["subject"], info["recording"])
            cands = ann_index.get(key) or ann_by_stem.get((info["group"], info["exercise"], info["norm_stem"]), {})
            if cands:
                chosen_id = annotator if annotator in cands else sorted(cands)[0]
                ap = cands[chosen_id]
                used_ann.add(ap)
                try:
                    ann = parse_anvil(ap)
                    lab = labels_from_annotation(ann)
                    row.update(
                        annotator=chosen_id, ann_path=str(ap.relative_to(root)).replace("\\", "/"),
                        evaluation=ann["evaluation"] or "", error_type=lab["error_type"], inc=lab["inc"],
                        bp_left=lab["bp"][0], bp_right=lab["bp"][1], bp_spine=lab["bp"][2],
                        spans_json=json.dumps(ann["spans"]), label_source="anvil",
                        duration_s=ann["duration"] or "",
                    )
                except Exception as e:  # anotação malformada
                    report["unmatched_annotations"].append(f"{ap} (erro ao ler: {e})")
        rows.append(row)

    for ann_files in ann_index.values():
        for ap in ann_files.values():
            if ap not in used_ann:
                report["unmatched_annotations"].append(str(ap.relative_to(root)))

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    report["n_rows"] = len(rows)
    report["rows"] = rows
    return report


def read_manifest(path: str | Path) -> list[dict]:
    rows = []
    with open(path, "r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["inc"] = int(r["inc"])
            r["bp"] = [int(r["bp_left"]), int(r["bp_right"]), int(r["bp_spine"])]
            r["aspect"] = float(r["aspect"] or DEFAULT_ASPECT)
            r["spans"] = json.loads(r.get("spans_json") or "[]")
            rows.append(r)
    return rows


def summarize(rows: list[dict]) -> str:
    c = Counter((r["group"], r["exercise"], r["inc"]) for r in rows)
    lines = ["grupo  exerc.  correta  incorreta  sem_rotulo"]
    keys = sorted({(g, e) for g, e, _ in c})
    for g, e in keys:
        lines.append(f"{g:<6} {e:<7} {c[(g, e, 0)]:>7} {c[(g, e, 1)]:>10} {c[(g, e, -1)]:>11}")
    return "\n".join(lines)
