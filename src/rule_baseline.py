#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Conventional (no-Qwen) control for the controlled CDEK synthetic renderer.

STRICT INPUT CONTRACT
---------------------
For every row the solver receives ONLY:
  * ``instruction`` (text)  -- deadline change is parsed from its template;
  * ``image`` (pixels)      -- the PNG named by the row's ``image`` field.
The image path is used exclusively to open pixels; its basename is never parsed.
``target``, ``scenario``, ``variant``, ``split``, ``id`` and ``pair_id`` are
NEVER read by the solver -- they are gold/metadata.  Gold is used only later,
by src/evaluate.py, to score the written predictions.

This is a RENDERER-SPECIFIC CONTROL, not general vision.  It exploits fixed
colours, fixed fonts, a fixed row-major node grid and the published edge
enumeration of src/generate.py.  It would break on a different renderer,
different palette/font, anti-aliasing changes, real maps or multiple changes
per image.  The renderer never prints e-IDs on the map, so literal OCR of an
edge ID is impossible; the ID is reconstructed from the detected node grid and
the renderer's deterministic enumeration, while Pillow template OCR reads the
(node) labels next to the red mark as a cross-check.

Usage:
  python3 src/rule_baseline.py --gold data/demo/dataset.jsonl \
      --root data/demo --out results/rules/predictions.jsonl \
      --details-out results/rules/diagnostics.jsonl --split test
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Need Pillow and numpy: python3 -m pip install Pillow numpy") from exc

# Fixed renderer constants (src/generate.py).  These are renderer knowledge,
# not gold answers.
C_NODE = (225, 235, 250)          # node fill, unique in the map body
C_ROAD = (150, 158, 170)          # road line
MAP_BODY_MARGIN = 110             # legend line sits at H-104; crop above it
ROW_GAP = 60                      # max within-row y spread
COL_GAP = 120                     # max within-column x spread
RED_MIN = 100                     # min red pixels to treat as a closure mark
FONT_SIZE = 16                    # node label font (f_node)
FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/System/Library/Fonts/Arial Unicode.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/local/share/fonts/dejavu/DejaVuSans.ttf",
)

DEADLINE_RE = re.compile(
    r"заказа\s+([A-Za-z]\d+)\s+изменён\s*—\s*новое\s+значение\s+(\d+)\s+минут",
    re.S,
)


def load_font(size: int):
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


FONT = load_font(FONT_SIZE)
OCR_S = 32
OCR_C = OCR_S // 2
OCR_R2 = 13 * 13
_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _letter_template(letter: str):
    box = FONT.getbbox(letter)
    tw, th = box[2] - box[0], box[3] - box[1]
    im = Image.new("L", (OCR_S, OCR_S), 0)
    ImageDraw.Draw(im).text(
        (int(round(OCR_C - tw / 2)), int(round(OCR_C - th / 2 - 1))),
        letter, font=FONT, fill=255,
    )
    return np.asarray(im, dtype=np.float64)


TEMPLATES = {L: _letter_template(L) for L in _LETTERS}


def parse_deadline(instruction: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for m in DEADLINE_RE.finditer(instruction):
        key, val = m.group(1), int(m.group(2))
        if 0 <= val <= 24 * 60:
            out[key] = val
    return out


def connected_components(mask, width: int, height: int):
    seen = set()
    out = []
    for y in range(height):
        for x in range(width):
            if not mask[y][x] or (x, y) in seen:
                continue
            stack = [(x, y)]
            seen.add((x, y))
            pts = []
            while stack:
                a, b = stack.pop()
                pts.append((a, b))
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = a + dx, b + dy
                    if 0 <= nx < width and 0 <= ny < height and mask[ny][nx] and (nx, ny) not in seen:
                        seen.add((nx, ny))
                        stack.append((nx, ny))
            out.append(pts)
    return out


def find_nodes(px, width: int, body_h: int) -> List[Tuple[float, float]]:
    mask = [[px[x, y] == C_NODE for x in range(width)] for y in range(body_h)]
    centers = []
    for pts in connected_components(mask, width, body_h):
        if 300 <= len(pts) <= 900:
            centers.append((sum(p[0] for p in pts) / len(pts),
                            sum(p[1] for p in pts) / len(pts)))
    return centers


def cluster(values: List[float], threshold: float) -> List[List[float]]:
    ordered = sorted(values)
    groups = [[ordered[0]]]
    for v in ordered[1:]:
        if v - groups[-1][-1] > threshold:
            groups.append([v])
        else:
            groups[-1].append(v)
    return groups


def build_grid(centers):
    y_groups = cluster([c[1] for c in centers], ROW_GAP)
    x_groups = cluster([c[0] for c in centers], COL_GAP)
    n_rows, n_cols = len(y_groups), len(x_groups)
    y_mid = [sum(g) / len(g) for g in y_groups]
    x_mid = [sum(g) / len(g) for g in x_groups]
    grid = [[None] * n_cols for _ in range(n_rows)]
    for x, y in centers:
        r = min(range(n_rows), key=lambda k: abs(y - y_mid[k]))
        c = min(range(n_cols), key=lambda k: abs(x - x_mid[k]))
        grid[r][c] = (x, y)
    return grid, n_rows, n_cols


def road_exists(px, p, q) -> bool:
    hits = total = 0
    for i in range(6, 45):
        t = i / 50.0
        if 0.42 <= t <= 0.58:          # midpoint label box hides the line
            continue
        x = round(p[0] * (1 - t) + q[0] * t)
        y = round(p[1] * (1 - t) + q[1] * t)
        total += 1
        if any(px[x + dx, y + dy] == C_ROAD for dy in range(-2, 3) for dx in range(-2, 3)):
            hits += 1
    return total > 0 and hits / total > 0.45


def reconstruct_edges(px, grid, n_rows: int, n_cols: int):
    edges = []
    for r in range(n_rows):
        for c in range(n_cols):
            idx = r * n_cols + c
            if c + 1 < n_cols and road_exists(px, grid[r][c], grid[r][c + 1]):
                edges.append({"id": "e%02d" % (len(edges) + 1),
                              "a": grid[r][c], "b": grid[r][c + 1], "ij": (idx, idx + 1)})
            if r + 1 < n_rows and road_exists(px, grid[r][c], grid[r + 1][c]):
                edges.append({"id": "e%02d" % (len(edges) + 1),
                              "a": grid[r][c], "b": grid[r + 1][c], "ij": (idx, idx + n_cols)})
            if c + 1 < n_cols and r + 1 < n_rows and road_exists(px, grid[r][c], grid[r + 1][c + 1]):
                edges.append({"id": "e%02d" % (len(edges) + 1),
                              "a": grid[r][c], "b": grid[r + 1][c + 1], "ij": (idx, idx + n_cols + 1)})
    return edges


def find_red(px, width: int, body_h: int):
    return [(x, y) for y in range(body_h) for x in range(width)
            if px[x, y][0] > 150 and px[x, y][1] < 100 and px[x, y][2] < 100]


def seg_distance(p, a, b):
    ax, ay = a; bx, by = b; px_, py_ = p
    dx, dy = bx - ax, by - ay
    t = max(0.0, min(1.0, ((px_ - ax) * dx + (py_ - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px_ - (ax + t * dx), py_ - (ay + t * dy)), t


def ocr_node_label(px, center) -> Tuple[str, float]:
    """Fixed-font template OCR of the label next to the closure mark."""
    cx, cy = int(round(center[0])), int(round(center[1]))
    act = np.zeros((OCR_S, OCR_S), dtype=np.float64)
    for y in range(OCR_S):
        for x in range(OCR_S):
            if (x - OCR_C) ** 2 + (y - OCR_C) ** 2 < OCR_R2:
                p = px[cx - OCR_C + x, cy - OCR_C + y]
                act[y, x] = 255.0 - (0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2])
    best = (0.0, "?")
    for letter, tmpl in TEMPLATES.items():
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                shifted = np.zeros_like(tmpl)
                ys = slice(max(0, dy), min(OCR_S, OCR_S + dy))
                xs = slice(max(0, dx), min(OCR_S, OCR_S + dx))
                sy = slice(max(0, -dy), min(OCR_S, OCR_S - dy))
                sx = slice(max(0, -dx), min(OCR_S, OCR_S - dx))
                shifted[ys, xs] = tmpl[sy, sx]
                a, b = act.ravel(), shifted.ravel()
                am, bm = a.mean(), b.mean()
                num = float(np.dot(a - am, b - bm))
                den = float(np.linalg.norm(a - am) * np.linalg.norm(b - bm))
                corr = num / den if den else 0.0
                if corr > best[0]:
                    best = (corr, letter)
    return best[1], best[0]


def solve(image_path: Path, instruction: str):
    target = {"closed_edges": [], "deadline_updates": parse_deadline(instruction)}
    diag: Dict[str, Any] = {"image_path": str(image_path)}
    img = Image.open(image_path).convert("RGB")
    width, height = img.size
    body_h = height - MAP_BODY_MARGIN
    px = img.load()
    centers = find_nodes(px, width, body_h)
    diag["nodes_detected"] = len(centers)
    if len(centers) < 4:
        diag["note"] = "node detection failed"
        return target, diag
    grid, n_rows, n_cols = build_grid(centers)
    diag["grid"] = [n_rows, n_cols]
    edges = reconstruct_edges(px, grid, n_rows, n_cols)
    diag["edges_reconstructed"] = len(edges)
    red = find_red(px, width, body_h)
    diag["red_pixels"] = len(red)
    if len(red) < RED_MIN:
        return target, diag
    scored = []
    for edge in edges:
        sc = sum(1 for p in red if (lambda d: d[0] < 9 and 0.02 < d[1] < 0.98)(
            seg_distance(p, edge["a"], edge["b"])))
        scored.append((sc, edge))
    scored.sort(key=lambda x: x[0], reverse=True)
    best_sc, best = scored[0]
    target["closed_edges"] = [best["id"]]
    diag["best_red_score"] = best_sc
    diag["runner_up_score"] = scored[1][0] if len(scored) > 1 else 0
    diag["grid_endpoints"] = ["%d" % v for v in (best["ij"][0], best["ij"][1])]
    labels = []
    for node_ij in best["ij"]:
        r, c = divmod(node_ij, n_cols)
        labels.append(ocr_node_label(px, grid[r][c]))
    diag["nearby_label_ocr"] = [[l, round(s, 3)] for l, s in labels]
    return target, diag


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gold", required=True, help="dataset JSONL (gold read ONLY by evaluate.py)")
    ap.add_argument("--root", required=True, help="directory containing the image field paths")
    ap.add_argument("--out", required=True, help="predictions JSONL output path")
    ap.add_argument("--details-out", default=None, help="optional diagnostics JSONL")
    ap.add_argument("--split", choices=["train", "val", "test"], default=None)
    args = ap.parse_args(argv)

    rows = [json.loads(line) for line in Path(args.gold).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.split:
        rows = [r for r in rows if r.get("split") == args.split]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    details = []
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            # INFERENCE INPUTS ONLY: instruction text and image pixels.
            instruction = row["instruction"]
            image_path = Path(args.root) / row["image"]
            target, diag = solve(image_path, instruction)
            rec = {"id": row["id"]}
            diag["id"] = row["id"]
            details.append(diag)
            fh.write(json.dumps({"id": row["id"],
                                 "prediction": json.dumps(target, ensure_ascii=False)},
                                ensure_ascii=False) + "\n")
    if args.details_out:
        dp = Path(args.details_out)
        dp.parent.mkdir(parents=True, exist_ok=True)
        dp.write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in details) + "\n",
                      encoding="utf-8")
    print("wrote %d predictions to %s" % (len(rows), out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
