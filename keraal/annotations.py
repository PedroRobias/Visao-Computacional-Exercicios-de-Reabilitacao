"""Leitura das anotações Anvil (.anvil) do KERAAL e conversão em rótulos de treino."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from .config import BODY_PARTS

# BothArms vira LeftArm + RightArm.
_BP_TO_VEC = {
    "leftarm": [1, 0, 0],
    "rightarm": [0, 1, 0],
    "botharms": [1, 1, 0],
    "spine": [0, 0, 1],
}


def parse_anvil(path: str | Path) -> dict:
    """Lê um arquivo .anvil e devolve um dict com avaliação global, erro global e trechos de erro.

    Os tempos (start/end) ficam em segundos, como no Anvil.
    """
    root = ET.parse(str(path)).getroot()
    out: dict = {"evaluation": None, "global_error": None, "spans": [], "duration": None}
    for track in root.iter("track"):
        name = (track.attrib.get("name") or "").strip().lower()
        for el in track.iter("el"):
            attrs = {
                (a.attrib.get("name") or "").strip().lower(): (a.text or "").strip()
                for a in el.iter("attribute")
            }
            try:
                start = float(el.attrib.get("start", 0))
                end = float(el.attrib.get("end", 0))
            except ValueError:
                start, end = 0.0, 0.0
            out["duration"] = max(out["duration"] or 0.0, end)
            if name == "global evaluation":
                if out["evaluation"] is None:
                    out["evaluation"] = attrs.get("evaluation") or None
            elif name == "global error":
                etype = attrs.get("type", "")
                if out["global_error"] is None and etype and etype.lower() != "none":
                    out["global_error"] = {
                        "type": etype,
                        "severity": attrs.get("evaluation"),
                        "bodypart": attrs.get("bodypart"),
                    }
            elif name == "temporal error":
                out["spans"].append(
                    {
                        "start": start,
                        "end": end,
                        "type": attrs.get("type"),
                        "severity": attrs.get("evaluation"),
                        "bodypart": attrs.get("bodypart"),
                    }
                )
    return out


def bodypart_vector(*names: str | None) -> list[int] | None:
    """União de partes do corpo -> [LeftArm, RightArm, Spine] em 0/1. None se nenhuma conhecida."""
    vec = [0, 0, 0]
    found = False
    for n in names:
        if not n:
            continue
        v = _BP_TO_VEC.get(n.strip().lower())
        if v is None:
            continue
        found = True
        vec = [max(a, b) for a, b in zip(vec, v)]
    return vec if found else None


def labels_from_annotation(ann: dict) -> dict:
    """Converte a anotação em rótulos.

    inc: 0 = correta, 1 = incorreta (inclui Incomplete e Motionless), -1 = sem rótulo.
    bp: [LeftArm, RightArm, Spine] em 0/1, ou -1 em cada posição quando desconhecido.
    error_type: texto (Error1/Error2/Error3/Other/...) ou "".
    """
    ev = (ann.get("evaluation") or "").strip().lower()
    if ev == "correct":
        return {"inc": 0, "bp": [0, 0, 0], "error_type": ""}
    if ev in ("incorrect", "incomplete", "motionless"):
        ge = ann.get("global_error") or {}
        names = [ge.get("bodypart")] + [s.get("bodypart") for s in ann.get("spans", [])]
        vec = bodypart_vector(*names) if ev == "incorrect" else None
        return {
            "inc": 1,
            "bp": vec if vec is not None else [-1, -1, -1],
            "error_type": ge.get("type") or ev,
        }
    return {"inc": -1, "bp": [-1, -1, -1], "error_type": ""}


assert len(BODY_PARTS) == 3
