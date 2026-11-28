#!/usr/bin/env python3
"""Нерегулярные синтетические дорожные сети (CDEK Gen3).

Контракт полностью совпадает с ``generate.build_graph``:

    nodes: [{"id", "col", "row", "px", "py"}, ...]
    edges: [{"id", "u", "v", "minutes"}, ...]

Размеры полотна берутся из модуля ``generate`` в момент вызова, поэтому
смена масштаба через ``generate.set_canvas_scale`` учитывается автоматически.
Модуль детерминирован при заданном ``random.Random`` и не использует сеть,
OSM, GPU или дополнительные библиотеки.
"""

from __future__ import annotations

import math
import random
from typing import Dict, Iterable, List, Sequence, Set, Tuple

import generate  # живые размеры полотна: атрибуты читаются на каждом вызове

# Радиус окружности узла в generate.render_map равен 16 px; запас нужен для
# подписей узлов и ромбов заказов.
MIN_SEPARATION = 46.0

Pair = Tuple[int, int]

__all__ = ["build_irregular_graph"]


def _node_id(index: int) -> str:
    if index < 26:
        return chr(ord("A") + index)
    return f"n{index + 1}"


def _axis_positions(
    rng: random.Random, low: float, high: float, count: int, step: float
) -> List[float]:
    """Монотонные, но неравномерные координаты линий сетки."""
    if count <= 1:
        return [(low + high) / 2.0]
    min_step = 0.70 * step
    coords = [low]
    for k in range(1, count):
        room = high - (count - k) * min_step
        candidate = coords[-1] + step * rng.uniform(0.78, 1.22)
        coords.append(min(candidate, room))
    coords[-1] = high
    return coords


def _place_nodes(
    rng: random.Random,
    xs: Sequence[float],
    ys: Sequence[float],
    cols: int,
    rows: int,
    step_x: float,
    step_y: float,
    jitter: float,
) -> List[Dict[str, float]]:
    """Лёгкий косой срез плюс локальный джиттер внутри своей ячейки."""
    jx = min(0.12 * step_x, 34.0) * jitter
    jy = min(0.12 * step_y, 26.0) * jitter
    shear_x = 0.055 * step_x
    shear_y = 0.055 * step_y
    placed: List[Dict[str, float]] = []
    for r in range(rows):
        for c in range(cols):
            px = xs[c] + shear_x * (r - (rows - 1) / 2.0) + rng.uniform(-jx, jx)
            py = ys[r] + shear_y * (c - (cols - 1) / 2.0) + rng.uniform(-jy, jy)
            # Сдвиги не должны выводить узел за поле карты.
            placed.append({
                "px": min(max(px, xs[0]), xs[-1]),
                "py": min(max(py, ys[0]), ys[-1]),
            })
    return placed


def _lattice_pairs(cols: int, rows: int) -> List[Pair]:
    pairs: List[Pair] = []
    for r in range(rows):
        for c in range(cols):
            i = r * cols + c
            if c + 1 < cols:
                pairs.append((i, i + 1))
            if r + 1 < rows:
                pairs.append((i, i + cols))
    return pairs


def _topology(rng: random.Random, cols: int, rows: int) -> Set[Pair]:
    """Остов + часть возвращённых связей + по одной диагонали на клетку."""
    lattice = _lattice_pairs(cols, rows)
    n = cols * rows
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    chosen: Set[Pair] = set()
    order = list(lattice)
    rng.shuffle(order)
    for u, v in order:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
            chosen.add((u, v))

    for u, v in lattice:
        if (u, v) not in chosen and rng.random() < 0.58:
            chosen.add((u, v))

    for r in range(rows - 1):
        for c in range(cols - 1):
            if rng.random() >= 0.34:
                continue
            if rng.random() < 0.5:
                u, v = r * cols + c, (r + 1) * cols + c + 1
            else:
                u, v = r * cols + c + 1, (r + 1) * cols + c
            chosen.add((min(u, v), max(u, v)))

    return _ensure_connected(chosen, lattice, n)


def _ensure_connected(chosen: Set[Pair], lattice: Sequence[Pair], n: int) -> Set[Pair]:
    """Защита: остов уже связен, но на всякий случай восстанавливаем пропуски."""
    if n <= 1:
        return chosen
    adjacency: List[List[int]] = [[] for _ in range(n)]
    for u, v in chosen:
        adjacency[u].append(v)
        adjacency[v].append(u)
    seen = {0}
    stack = [0]
    while stack:
        u = stack.pop()
        for v in adjacency[u]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    if len(seen) == n:
        return chosen
    chosen.update((min(u, v), max(u, v)) for u, v in lattice)
    return chosen


def _short_accesses(
    rng: random.Random,
    pos: List[Dict[str, float]],
    pairs: Iterable[Pair],
    cols: int,
    strength: float,
) -> None:
    """Смещаем концы нескольких рёбер, получая короткие подъезды."""
    if strength <= 0.0:
        return
    axis_pairs = [
        (u, v) for u, v in sorted(pairs)
        if v - u == 1 or v - u == cols
    ]
    rng.shuffle(axis_pairs)
    target = min(3, max(1, len(axis_pairs) // 8))
    moved: Set[int] = set()
    count = 0
    for u, v in axis_pairs:
        if count >= target:
            break
        a, b = (u, v) if rng.random() < 0.5 else (v, u)
        if a in moved or b in moved:
            continue
        factor = strength * rng.uniform(0.42, 0.58)
        pa, pb = pos[a], pos[b]
        distance = math.hypot(pb["px"] - pa["px"], pb["py"] - pa["py"])
        if distance * (1.0 - factor) < MIN_SEPARATION:
            continue
        pa["px"] += factor * (pb["px"] - pa["px"])
        pa["py"] += factor * (pb["py"] - pa["py"])
        moved.add(a)
        count += 1


def _layout_ok(
    pos: Sequence[Dict[str, float]],
    x0: float, x1: float, y0: float, y1: float,
) -> bool:
    for p in pos:
        if not (x0 <= p["px"] <= x1 and y0 <= p["py"] <= y1):
            return False
    for i in range(len(pos)):
        for j in range(i + 1, len(pos)):
            if math.hypot(pos[j]["px"] - pos[i]["px"],
                          pos[j]["py"] - pos[i]["py"]) < MIN_SEPARATION:
                return False
    return True


def build_irregular_graph(
    rng: random.Random, cols: int, rows: int
) -> Tuple[List[dict], List[dict]]:
    """Детерминированная нерегулярная сеть; контракт как у generate.build_graph."""
    cols = max(1, int(cols))
    rows = max(1, int(rows))
    x0 = float(generate.MARGIN_X)
    x1 = float(generate.IMG_W - generate.MARGIN_X)
    y0 = float(generate.MARGIN_TOP)
    y1 = float(generate.IMG_H - generate.MARGIN_BOTTOM)
    step_x = (x1 - x0) / max(1, cols - 1)
    step_y = (y1 - y0) / max(1, rows - 1)

    xs = _axis_positions(rng, x0, x1, cols, step_x)
    ys = _axis_positions(rng, y0, y1, rows, step_y)
    pairs = _topology(rng, cols, rows)

    pos: List[Dict[str, float]] = []
    for attempt in range(12):
        strength = 0.75 ** attempt
        candidate = _place_nodes(rng, xs, ys, cols, rows, step_x, step_y, strength)
        _short_accesses(rng, candidate, pairs, cols, strength)
        pos = candidate
        if _layout_ok(pos, x0, x1, y0, y1):
            break
    else:
        pos = _place_nodes(rng, xs, ys, cols, rows, step_x, step_y, 0.0)

    nodes: List[dict] = []
    for i, p in enumerate(pos):
        r, c = divmod(i, cols)
        nodes.append(
            {
                "id": _node_id(i),
                "col": c,
                "row": r,
                "px": round(float(p["px"]), 3),
                "py": round(float(p["py"]), 3),
            }
        )

    edges: List[dict] = []
    for u, v in sorted(pairs):
        dist = math.hypot(
            nodes[v]["px"] - nodes[u]["px"],
            nodes[v]["py"] - nodes[u]["py"],
        )
        edges.append(
            {
                "id": f"e{len(edges) + 1:02d}",
                "u": nodes[u]["id"],
                "v": nodes[v]["id"],
                "minutes": max(3, int(round(dist / 24.0))),
            }
        )
    return nodes, edges
