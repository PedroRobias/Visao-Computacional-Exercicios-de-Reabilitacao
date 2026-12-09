"""Localiza os vídeos do REHAB26 e lê só os quadros pedidos (decodificação sequencial, sem seek)."""
from __future__ import annotations

import re
from pathlib import Path

import cv2

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def index_videos(root) -> dict:
    """{(video_id, cam): caminho}. O nome exato dos arquivos do Zenodo não foi conferido: aceita qualquer
    caminho que contenha o exercício (ex1/ex6/ex7), a pessoa e a câmera (cam1, cam_1, camera1...)."""
    root = Path(root)
    out, found = {}, []
    for p in root.rglob("*"):
        if p.suffix.lower() in VIDEO_EXT:
            found.append(p)
    for p in found:
        low = str(p.relative_to(root)).lower().replace("\\", "/")
        m_ex = re.search(r"ex(\d)", low)
        m_cam = re.search(r"cam(?:era)?[_\- ]?(\d)", low)
        if not (m_ex and m_cam):
            continue
        for person in ("honza", "mima", "petra", "terka", "vasil"):
            if person in low:
                out[(f"ex{m_ex.group(1)}_{person.capitalize()}", int(m_cam.group(1)))] = p
    return out


def video_info(path) -> tuple[int, int, int]:
    cap = cv2.VideoCapture(str(path))
    n, w, h = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return n, w, h


def read_frames(path, wanted):
    """Gera (índice, quadro BGR) para cada índice em `wanted` (ordem crescente); para no último pedido."""
    wanted = sorted(set(int(i) for i in wanted))
    if not wanted:
        return
    cap = cv2.VideoCapture(str(path))
    i, k, last = 0, 0, wanted[-1]
    while k < len(wanted) and i <= last:
        if not cap.grab():
            break
        if i == wanted[k]:
            ok, frame = cap.retrieve()
            if ok:
                yield i, frame
            k += 1
        i += 1
    cap.release()
