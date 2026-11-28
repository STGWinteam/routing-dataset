#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Детерминированный генератор синтетического мультимодального набора CDEK.

Для каждого района (district) создаётся группа из трёх вариантов одного и того
же сценария:

  base     — исходная карта и исходный текст задания;
  road     — единственное отличие от base: на PNG-карте показана закрытая
             дорога. Текст задания и PNG базового варианта не меняются
             никак иначе;
  deadline — единственное отличие от base: в тексте задания сообщается об
             изменении срока доставки одного заказа. PNG-карта побайтово
             совпадает с base.

Закрытие дороги передаётся ТОЛЬКО изображением, изменение срока — ТОЛЬКО
текстом. Поля ``target`` и ``scenario`` являются разметкой/метаданными и не
относятся к входам модели: модель видит только ``image`` и ``instruction``.
Поле ``scenario`` полностью одинаково для всех трёх вариантов группы и
ВСЕГДА содержит исходные сроки до изменения. Иначе маршрутизация по
предсказанию получила бы ответ из оракула даже тогда, когда модель не
заметила изменение в тексте. Обновлённый срок живёт только в ``instruction``
и ``target``. Никакие маршруты и никакие «улучшенные» пути не вычисляются и не
утверждаются — цель задания состоит в извлечении двух типов изменений.

Запуск:
    python3 src/generate.py --help
    python3 src/generate.py --out data/demo --districts 12 --seed 7
    python3 src/generate.py --out data/demo --validate-only
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from PIL import Image, ImageChops, ImageDraw, ImageFont
except ImportError as exc:  # pragma: no cover - зависит от окружения
    raise SystemExit("Для генерации карт нужен Pillow: python3 -m pip install Pillow") from exc


VARIANTS: Tuple[str, str, str] = ("base", "road", "deadline")
SPLITS: Tuple[str, str, str] = ("train", "val", "test")

ROW_KEYS = {
    "id",
    "district_id",
    "pair_id",
    "variant",
    "split",
    "image",
    "instruction",
    "target",
    "scenario",
}
EDGE_KEYS = {"id", "u", "v", "minutes"}
ORDER_KEYS = {"id", "node", "earliest", "deadline"}
VEHICLE_KEYS = {"id", "start", "end", "start_minute"}

FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/System/Library/Fonts/Arial Unicode.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/local/share/fonts/dejavu/DejaVuSans.ttf",
)

BASE_IMG_W, BASE_IMG_H = 1200, 860
BASE_MARGIN_X, BASE_MARGIN_TOP, BASE_MARGIN_BOTTOM = 110, 120, 190
IMG_W, IMG_H = BASE_IMG_W, BASE_IMG_H
MARGIN_X, MARGIN_TOP, MARGIN_BOTTOM = (
    BASE_MARGIN_X, BASE_MARGIN_TOP, BASE_MARGIN_BOTTOM,
)
CANVAS_SCALE = 1.0


def set_canvas_scale(scale: float) -> None:
    """Масштаб полотна только для режима подписей ID рёбер.

    При scale=1.0 (умолчание) все размеры совпадают с V1. Функция пересчитывает
    размеры из БАЗОВЫХ констант, поэтому повторный вызов не накапливает масштаб.
    """
    global IMG_W, IMG_H, MARGIN_X, MARGIN_TOP, MARGIN_BOTTOM, CANVAS_SCALE
    value = float(scale)
    if not 1.0 <= value <= 3.0:
        raise ValueError("масштаб полотна должен быть в диапазоне 1.0..3.0")
    CANVAS_SCALE = value
    IMG_W = int(round(BASE_IMG_W * value))
    IMG_H = int(round(BASE_IMG_H * value))
    MARGIN_X = int(round(BASE_MARGIN_X * value))
    MARGIN_TOP = int(round(BASE_MARGIN_TOP * value))
    MARGIN_BOTTOM = int(round(BASE_MARGIN_BOTTOM * value))


# Цвета карты (фиксированы для воспроизводимости).
C_BG = (250, 250, 248)
C_ROAD = (150, 158, 170)
C_ROAD_TEXT = (70, 80, 95)
C_NODE_FILL = (225, 235, 250)
C_NODE_EDGE = (40, 70, 120)
C_NODE_TEXT = (25, 45, 80)
C_ORDER = (235, 125, 35)
C_ORDER_EDGE = (150, 70, 15)
C_COURIER = (55, 110, 205)
C_CLOSED = (205, 35, 45)
C_TEXT = (25, 30, 40)
# Подписи ID рёбер (только в опциональном режиме): светло-жёлтая плашка,
# заметно отличная от серых минут и красного закрытия.
C_EDGE_ID_BG = (255, 246, 209)
C_EDGE_ID_BORDER = (150, 105, 20)
C_EDGE_ID_TEXT = (90, 60, 10)


def rects_overlap(a: Tuple[float, float, float, float],
                  b: Tuple[float, float, float, float],
                  margin: float = 2.0) -> bool:
    """Пересечение двух прямоугольников (x0,y0,x1,y1) с допуском."""
    return not (
        a[2] + margin < b[0] or b[2] + margin < a[0]
        or a[3] + margin < b[1] or b[3] + margin < a[1]
    )


# ---------------------------------------------------------------------------
# Утилиты
# ---------------------------------------------------------------------------


def clock(minutes: int) -> str:
    """Минуты от полуночи -> часы:минуты (для читаемого текста задания)."""
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def load_font(size: int):
    """Стабильный шрифт: первый доступный из фиксированного списка."""
    for path in FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def text_size(draw: ImageDraw.ImageDraw, text: str, font) -> Tuple[int, int]:
    box = draw.textbbox((0, 0), text, font=font)
    return box[2] - box[0], box[3] - box[1]


def dashed_line(
    draw: ImageDraw.ImageDraw,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    fill: Tuple[int, int, int],
    width: int,
    dash: int = 14,
    gap: int = 9,
) -> None:
    """Отрезок с пунктиром; длина и фаза фиксированы."""
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    length = (dx * dx + dy * dy) ** 0.5
    if length == 0:
        return
    ux, uy = dx / length, dy / length
    pos = 0.0
    while pos < length:
        end = min(pos + dash, length)
        draw.line(
            [
                (p1[0] + ux * pos, p1[1] + uy * pos),
                (p1[0] + ux * end, p1[1] + uy * end),
            ],
            fill=fill,
            width=width,
        )
        pos += dash + gap


def split_for(index: int, total: int) -> str:
    """Группировка по району: все варианты района получают один split."""
    n_train = max(1, int(round(total * 0.70)))
    n_val = max(1, int(round(total * 0.15)))
    if n_train + n_val >= total:
        n_train = max(1, total - 2)
        n_val = 1
    if index < n_train:
        return "train"
    if index < n_train + n_val:
        return "val"
    return "test"


# ---------------------------------------------------------------------------
# Сценарий: граф, заказы, курьеры
# ---------------------------------------------------------------------------


def build_graph(rng: random.Random, cols: int, rows: int) -> Tuple[List[dict], List[dict]]:
    """Решётка дорог с лёгким джитером и редкими диагоналями."""
    nodes: List[dict] = []
    usable_w = IMG_W - 2 * MARGIN_X
    usable_h = IMG_H - MARGIN_TOP - MARGIN_BOTTOM
    for r in range(rows):
        for c in range(cols):
            i = r * cols + c
            px = MARGIN_X + (usable_w * c / max(1, cols - 1)) + rng.uniform(-16, 16)
            py = MARGIN_TOP + (usable_h * r / max(1, rows - 1)) + rng.uniform(-14, 14)
            nodes.append(
                {
                    "id": chr(ord("A") + i),
                    "col": c,
                    "row": r,
                    "px": round(float(px), 3),
                    "py": round(float(py), 3),
                }
            )

    edges: List[dict] = []
    pairs: List[Tuple[int, int]] = []
    for r in range(rows):
        for c in range(cols):
            i = r * cols + c
            if c + 1 < cols:
                pairs.append((i, i + 1))
            if r + 1 < rows:
                pairs.append((i, i + cols))
            if c + 1 < cols and r + 1 < rows and rng.random() < 0.28:
                pairs.append((i, i + cols + 1))

    for i, j in pairs:
        dist = ((nodes[i]["px"] - nodes[j]["px"]) ** 2 + (nodes[i]["py"] - nodes[j]["py"]) ** 2) ** 0.5
        edges.append(
            {
                "id": f"e{len(edges) + 1:02d}",
                "u": nodes[i]["id"],
                "v": nodes[j]["id"],
                "minutes": max(3, int(round(dist / 24.0))),
            }
        )
    return nodes, edges


def build_orders(rng: random.Random, nodes: List[dict], count: int) -> List[dict]:
    ids = [n["id"] for n in nodes]
    orders: List[dict] = []
    for k in range(count):
        earliest = rng.randint(8 * 60, 10 * 60)
        deadline = min(20 * 60, earliest + rng.randint(240, 540))
        deadline = max(deadline, earliest + 120)
        orders.append(
            {
                "id": f"o{k + 1:02d}",
                "node": rng.choice(ids),
                "earliest": earliest,
                "deadline": deadline,
            }
        )
    return orders


def build_vehicles(rng: random.Random, nodes: List[dict], count: int) -> List[dict]:
    ids = [n["id"] for n in nodes]
    count = max(1, min(count, len(ids)))
    vehicles: List[dict] = []
    for k in range(count):
        start = rng.choice(ids)
        end = rng.choice([x for x in ids if x != start])
        vehicles.append(
            {
                "id": f"k{k + 1:02d}",
                "start": start,
                "end": end,
                "start_minute": rng.randint(8 * 60, 9 * 60 + 30),
            }
        )
    return vehicles


def instruction_text(deadline_update: Optional[Tuple[str, int]],
                     label_edge_ids: bool = False) -> str:
    """Текст для модели. Для base и road он побайтово одинаков."""
    if not label_edge_ids:
        base = (
            "Вы — диспетчер доставки CDEK. На карте района изображены дороги "
            "(рёбра с временами проезда в минутах), заказы и курьеры.\n"
            "Определите, какие рёбра закрыты для проезда, и у каких заказов "
            "изменён срок доставки.\n"
            "Ответьте строго одним JSON-объектом без пояснений:\n"
            '{"closed_edges": ["<идентификатор ребра>"], '
            '"deadline_updates": {"<идентификатор заказа>": <минуты от полуночи>}}\n'
            'Если закрытых рёбер или изменений сроков нет, используйте '
            '{"closed_edges": [], "deadline_updates": {}}.'
        )
    else:
        base = (
            "Вы — диспетчер доставки CDEK. На карте района изображены дороги, "
            "заказы и курьеры.\n"
            "У каждого ребра есть идентификатор (например, e01): он показан в "
            "светло-жёлтой плашке у одного из концов ребра. Число посередине "
            "ребра — время проезда в минутах, а не идентификатор ребра.\n"
            "Закрытая дорога выделена красным пунктиром с крестиком и подписью "
            "«ЗАКРЫТО» прямо на ребре. Текст внизу карты — легенда, а не закрытая "
            "дорога.\n"
            "Определите, какие рёбра закрыты для проезда, и у каких заказов "
            "изменён срок доставки.\n"
            "Ответьте строго одним JSON-объектом без пояснений:\n"
            '{"closed_edges": ["<идентификатор ребра>"], '
            '"deadline_updates": {"<идентификатор заказа>": <минуты от полуночи>}}\n'
            'Если закрытых рёбер или изменений сроков нет, используйте '
            '{"closed_edges": [], "deadline_updates": {}}.'
        )
    if deadline_update is None:
        return base
    order_id, minutes = deadline_update
    return base + (
        f"\nОбновление: срок доставки заказа {order_id} изменён — новое значение "
        f"{minutes} минут от полуночи ({clock(minutes)}). Остальные условия не изменились."
    )


# ---------------------------------------------------------------------------
# Отрисовка карты
# ---------------------------------------------------------------------------


def render_map(
    path: Path,
    district_id: str,
    nodes: List[dict],
    edges: List[dict],
    orders: List[dict],
    vehicles: List[dict],
    closed_edge: Optional[str],
    label_edge_ids: bool = False,
) -> None:
    """Детерминированная PNG-карта. Единственный визуальный признак варианта road —
    красный пунктир и крест на закрытом ребре. При label_edge_ids=True на каждом
    ребре рисуется читаемый ID в светло-жёлтой плашке; плашки рисуются поверх
    закрытия, поэтому ID закрытого ребра остаётся видимым.
    """
    img = Image.new("RGB", (IMG_W, IMG_H), C_BG)
    draw = ImageDraw.Draw(img)

    def fpx(size: float) -> int:
        return max(1, int(round(size * CANVAS_SCALE)))

    f_title = load_font(fpx(22))
    f_node = load_font(fpx(16))
    f_edge = load_font(fpx(13))
    f_courier = load_font(fpx(13))
    f_legend = load_font(fpx(15))

    pos = {n["id"]: (n["px"], n["py"]) for n in nodes}

    draw.text((fpx(40), fpx(24)), f"Карта района {district_id} · CDEK", font=f_title, fill=C_TEXT)

    # Дороги и подписи времени проезда.
    for edge in edges:
        p1, p2 = pos[edge["u"]], pos[edge["v"]]
        draw.line([p1, p2], fill=C_ROAD, width=5)
        mx, my = (p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0
        label = str(edge["minutes"])
        tw, th = text_size(draw, label, f_edge)
        draw.rectangle(
            [mx - tw / 2 - 4, my - th / 2 - 3, mx + tw / 2 + 4, my + th / 2 + 3],
            fill=C_BG,
        )
        draw.text((mx - tw / 2, my - th / 2 - 2), label, font=f_edge, fill=C_ROAD_TEXT)

    # Закрытая дорога — ONLY visual difference; рисуется поверх дороги.
    if closed_edge is not None:
        edge = next(e for e in edges if e["id"] == closed_edge)
        p1, p2 = pos[edge["u"]], pos[edge["v"]]
        dashed_line(draw, p1, p2, C_CLOSED, 9)
        mx, my = (p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0
        r = 17
        draw.line([(mx - r, my - r), (mx + r, my + r)], fill=C_CLOSED, width=7)
        draw.line([(mx - r, my + r), (mx + r, my - r)], fill=C_CLOSED, width=7)
        label = "ЗАКРЫТО"
        tw, th = text_size(draw, label, f_edge)
        draw.rectangle(
            [mx - tw / 2 - 5, my + 24, mx + tw / 2 + 5, my + 26 + th],
            fill=(255, 255, 255),
        )
        draw.text((mx - tw / 2, my + 24), label, font=f_edge, fill=C_CLOSED)

    # Курьеры: пунктирная линия от старта к финишу и маркер у старта.
    for vehicle in vehicles:
        p1, p2 = pos[vehicle["start"]], pos[vehicle["end"]]
        dashed_line(draw, p1, p2, C_COURIER, 2, dash=8, gap=8)
        x, y = p1
        draw.polygon(
            [(x, y - 30), (x - 9, y - 14), (x + 9, y - 14)],
            fill=C_COURIER,
        )
        label = vehicle["id"]
        tw, th = text_size(draw, label, f_courier)
        draw.rectangle([x + 12, y - 34, x + 16 + tw, y - 34 + th + 4], fill=(255, 255, 255))
        draw.text((x + 14, y - 33), label, font=f_courier, fill=C_COURIER)

    # Узлы графа.
    for node in nodes:
        x, y = node["px"], node["py"]
        draw.ellipse([x - 16, y - 16, x + 16, y + 16], fill=C_NODE_FILL, outline=C_NODE_EDGE, width=3)
        label = node["id"]
        tw, th = text_size(draw, label, f_node)
        draw.text((x - tw / 2, y - th / 2 - 1), label, font=f_node, fill=C_NODE_TEXT)

    # Заказы: по одному ромбу на заказ, вокруг узла.
    per_node: Dict[str, int] = {}
    offsets = (
        (-28, -28),
        (0, -32),
        (28, -28),
        (-32, 0),
        (32, 0),
        (-28, 28),
        (0, 32),
        (28, 28),
    )
    for order in orders:
        idx = per_node.get(order["node"], 0)
        per_node[order["node"]] = idx + 1
        ox, oy = offsets[idx % len(offsets)]
        x = pos[order["node"]][0] + ox
        y = pos[order["node"]][1] + oy
        s = 7
        draw.polygon([(x, y - s), (x + s, y), (x, y + s), (x - s, y)], fill=C_ORDER, outline=C_ORDER_EDGE)

    # Опциональные подписи ID рёбер. Рисуются ПОСЛЕ закрытия и всех маркеров,
    # поэтому ID закрытого ребра не перекрывается красным крестом. Позиция
    # детерминирована и одинакова в base и road: разница между ними — только
    # оверлей закрытия.
    if label_edge_ids:
        occupied: List[Tuple[float, float, float, float]] = []
        for node in nodes:
            nx, ny = node["px"], node["py"]
            occupied.append((nx - 18, ny - 18, nx + 18, ny + 18))
        f_id = load_font(fpx(13))
        for edge in edges:
            p1, p2 = pos[edge["u"]], pos[edge["v"]]
            label = edge["id"]
            tw, th = text_size(draw, label, f_id)
            dx, dy = p2[0] - p1[0], p2[1] - p1[1]
            length = max(1.0, math.hypot(dx, dy))
            ux, uy = dx / length, dy / length
            candidates: List[Tuple[float, float]] = []
            for base, direction in ((p1, 1.0), (p2, -1.0)):
                vx, vy = ux * direction, uy * direction
                for along, perp in (
                    (36.0, 16.0), (36.0, 30.0),
                    (length * 0.25, 18.0), (length * 0.25, 32.0),
                    (length * 0.5, 22.0), (length * 0.5, 38.0),
                ):
                    for side in (1.0, -1.0):
                        ox, oy = -vy * side, vx * side
                        candidates.append((
                            base[0] + vx * along + ox * perp,
                            base[1] + vy * along + oy * perp,
                        ))
            chosen = candidates[0]
            chosen_rect = tuple(int(round(v)) for v in (
                chosen[0] - tw / 2 - 4, chosen[1] - th / 2 - 4,
                chosen[0] + tw / 2 + 4, chosen[1] + th / 2 + 4,
            ))
            for cx, cy in candidates:
                rect = tuple(int(round(v)) for v in (
                    cx - tw / 2 - 4, cy - th / 2 - 4,
                    cx + tw / 2 + 4, cy + th / 2 + 4,
                ))
                if not any(rects_overlap(rect, other) for other in occupied):
                    chosen, chosen_rect = (cx, cy), rect
                    break
            draw.rounded_rectangle(
                chosen_rect, radius=4, fill=C_EDGE_ID_BG,
                outline=C_EDGE_ID_BORDER, width=1,
            )
            draw.text(
                (chosen[0] - tw / 2, chosen[1] - th / 2 - 1), label,
                font=f_id, fill=C_EDGE_ID_TEXT,
            )
            occupied.append(chosen_rect)

    # Легенда полностью одинакова во всех вариантах (чтобы base и deadline
    # давали побайтово идентичные файлы).
    ly = IMG_H - fpx(88)
    draw.line([(fpx(40), ly - fpx(16)), (IMG_W - fpx(40), ly - fpx(16))], fill=(215, 215, 215), width=1)
    draw.text((fpx(40), ly), "Серые линии — дороги, числа у линий — минуты проезда.", font=f_legend, fill=C_TEXT)
    draw.text((fpx(40), ly + fpx(26)), "Оранжевые ромбы — заказы; синие маркеры — курьеры.", font=f_legend, fill=C_TEXT)
    draw.text((fpx(660), ly), "Красный пунктир и крест — закрытая дорога.", font=f_legend, fill=C_CLOSED)
    if label_edge_ids:
        draw.text(
            (fpx(660), ly + fpx(26)),
            "Светло-жёлтые плашки у дорог — идентификаторы рёбер (e01, e02, ...).",
            font=f_legend, fill=C_TEXT,
        )
    else:
        draw.text((fpx(660), ly + fpx(26)), "Обозначения: рёбра e01…, заказы o01…, курьеры k01…", font=f_legend, fill=C_TEXT)

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")


# ---------------------------------------------------------------------------
# Сборка строк набора
# ---------------------------------------------------------------------------


def build_district_rows(
    seed: int,
    district_index: int,
    total_districts: int,
    args: argparse.Namespace,
    images_dir_name: Path,
    images_dir_abs: Path,
) -> Tuple[List[dict], dict]:
    rng = random.Random(seed * 100003 + district_index * 7919 + 17)
    district_id = f"district-{district_index + 1:02d}"
    pair_id = f"{district_id}-pair"
    split = split_for(district_index, total_districts)

    cols = rng.randint(4, 5)
    rows = rng.randint(4, 5)
    nodes, edges = build_graph(rng, cols, rows)
    order_count = rng.randint(args.orders_min, args.orders_max)
    orders = build_orders(rng, nodes, order_count)
    vehicles = build_vehicles(rng, nodes, rng.randint(args.couriers_min, args.couriers_max))

    # Закрываем одно из более длинных рёбер — оно заметнее на карте.
    candidates = sorted(edges, key=lambda e: (-e["minutes"], e["id"]))
    closed_edge = candidates[rng.randrange(max(1, min(4, len(candidates))))]["id"]

    # Уменьшаем срок одного заказа. Новый срок не может быть раньше earliest.
    target_order = rng.choice(orders)
    deadline_minutes = max(
        target_order["earliest"] + 60,
        target_order["deadline"] - rng.randint(45, 90),
    )
    deadline_order_id = target_order["id"]

    # scenario — неизменяемая часть группы: все три варианта получают один и
    # тот же граф, те же заказы с ИСХОДНЫМИ сроками и тех же курьеров.
    # Обновлённый срок живёт только в instruction и target.
    rows: List[dict] = []
    for variant in VARIANTS:
        image_file = f"{district_id}-{variant}.png"
        render_map(
            images_dir_abs / image_file,
            district_id,
            nodes,
            edges,
            orders,
            vehicles,
            closed_edge if variant == "road" else None,
            label_edge_ids=args.label_edge_ids,
        )
        row: Dict[str, Any] = {
            "id": f"{district_id}-{variant}",
            "district_id": district_id,
            "pair_id": pair_id,
            "variant": variant,
            "split": split,
            "image": str(images_dir_name / image_file),
            "instruction": instruction_text(
                (deadline_order_id, deadline_minutes) if variant == "deadline" else None,
                label_edge_ids=args.label_edge_ids,
            ),
            "target": {
                "closed_edges": [closed_edge] if variant == "road" else [],
                "deadline_updates": (
                    {deadline_order_id: deadline_minutes} if variant == "deadline" else {}
                ),
            },
            "scenario": {
                "edges": copy.deepcopy(edges),
                "orders": copy.deepcopy(orders),
                "vehicles": copy.deepcopy(vehicles),
            },
        }
        rows.append(row)

    meta = {
        "district_id": district_id,
        "split": split,
        "nodes": len(nodes),
        "edges": len(edges),
        "orders": len(orders),
        "couriers": len(vehicles),
    }
    return rows, meta


# ---------------------------------------------------------------------------
# Проверка контракта
# ---------------------------------------------------------------------------


def validate_dataset(rows: List[dict], out_dir: Path,
                     label_edge_ids: bool = False) -> Dict[str, Any]:
    """Проверяет контракт и модальности. Возвращает сводку."""
    errors: List[str] = []

    def check(cond: bool, message: str) -> None:
        if not cond:
            errors.append(message)

    by_pair: Dict[str, List[dict]] = {}
    for row in rows:
        rid = row.get("id", "<без id>")
        check(set(row.keys()) == ROW_KEYS, f"{rid}: неверный набор полей")
        check(row.get("variant") in VARIANTS, f"{rid}: неверный variant")
        check(row.get("split") in SPLITS, f"{rid}: неверный split")
        check(isinstance(row.get("pair_id"), str), f"{rid}: pair_id не строка")
        check(isinstance(row.get("district_id"), str), f"{rid}: district_id не строка")
        check(isinstance(row.get("instruction"), str) and bool(row["instruction"]), f"{rid}: пустой instruction")
        check(isinstance(row.get("image"), str), f"{rid}: image не строка")

        image_rel = Path(row.get("image", ""))
        check(not image_rel.is_absolute() and ".." not in image_rel.parts, f"{rid}: image не относительный путь")
        image_path = out_dir / image_rel
        check(image_path.exists(), f"{rid}: нет файла карты {image_path}")
        if image_path.exists():
            with open(image_path, "rb") as handle:
                check(handle.read(8) == b"\x89PNG\r\n\x1a\n", f"{rid}: файл не PNG")

        target = row.get("target", {})
        check(set(target.keys()) == {"closed_edges", "deadline_updates"}, f"{rid}: неверные поля target")
        check(isinstance(target.get("closed_edges"), list), f"{rid}: closed_edges не список")
        check(isinstance(target.get("deadline_updates"), dict), f"{rid}: deadline_updates не словарь")
        check(
            all(isinstance(x, str) for x in target.get("closed_edges", [])),
            f"{rid}: closed_edges содержит не строки",
        )
        check(
            all(
                isinstance(k, str) and isinstance(v, int) and 0 <= v < 24 * 60
                for k, v in target.get("deadline_updates", {}).items()
            ),
            f"{rid}: deadline_updates содержит некорректные значения",
        )

        scenario = row.get("scenario", {})
        check(set(scenario.keys()) == {"edges", "orders", "vehicles"}, f"{rid}: неверные поля scenario")
        edges = scenario.get("edges", [])
        orders = scenario.get("orders", [])
        vehicles = scenario.get("vehicles", [])
        check(bool(edges) and all(set(e) == EDGE_KEYS for e in edges), f"{rid}: неверные edges")
        check(all(isinstance(e.get("minutes"), int) and e["minutes"] > 0 for e in edges), f"{rid}: неверные минуты")
        check(bool(orders) and all(set(o) == ORDER_KEYS for o in orders), f"{rid}: неверные orders")
        check(
            all(isinstance(o.get("earliest"), int) and isinstance(o.get("deadline"), int) and o["deadline"] > o["earliest"] for o in orders),
            f"{rid}: неверные сроки заказов",
        )
        check(all(set(v) == VEHICLE_KEYS for v in vehicles), f"{rid}: неверные vehicles")
        check(2 <= len(vehicles) <= 4, f"{rid}: число курьеров вне диапазона 2–4")

        edge_ids = [e["id"] for e in edges]
        order_ids = [o["id"] for o in orders]
        node_ids = {e["u"] for e in edges} | {e["v"] for e in edges}
        check(len(edge_ids) == len(set(edge_ids)), f"{rid}: повторяющиеся id рёбер")
        check(len(order_ids) == len(set(order_ids)), f"{rid}: повторяющиеся id заказов")
        check(all(o["node"] in node_ids for o in orders), f"{rid}: заказ вне графа")
        check(all(v["start"] in node_ids and v["end"] in node_ids for v in vehicles), f"{rid}: курьер вне графа")
        check(all(x in edge_ids for x in target["closed_edges"]), f"{rid}: закрытое ребро не найдено")
        check(all(x in order_ids for x in target["deadline_updates"]), f"{rid}: заказ из target не найден")

        # Обновлённый срок в target: не раньше earliest и строго раньше
        # ИСХОДНОго срока, который хранится в scenario.
        for changed_id, changed_value in target["deadline_updates"].items():
            source = next((o for o in orders if o["id"] == changed_id), None)
            if source is None:
                continue
            check(changed_value >= source["earliest"], f"{rid}: обновлённый срок раньше earliest")
            check(changed_value < source["deadline"], f"{rid}: обновлённый срок не раньше исходного")

        variant = row.get("variant")
        if variant == "base":
            check(target["closed_edges"] == [] and target["deadline_updates"] == {}, f"{rid}: base должен быть пустым")
        elif variant == "road":
            check(len(target["closed_edges"]) == 1 and target["deadline_updates"] == {}, f"{rid}: road — только закрытое ребро")
        elif variant == "deadline":
            check(target["closed_edges"] == [] and len(target["deadline_updates"]) == 1, f"{rid}: deadline — только срок")
            changed_id = next(iter(target["deadline_updates"]))
            check(f"{changed_id} изменён" in row["instruction"], f"{rid}: изменение не описано в тексте")

        by_pair.setdefault(row.get("pair_id", ""), []).append(row)

    check(len({row["id"] for row in rows}) == len(rows), "повторяющиеся id строк")

    image_bytes: Dict[str, bytes] = {}
    for pair_id, group in by_pair.items():
        variants = {r["variant"]: r for r in group}
        check(set(variants) == set(VARIANTS), f"{pair_id}: дожно быть три варианта")
        if set(variants) != set(VARIANTS):
            continue
        check(len({r["split"] for r in group}) == 1, f"{pair_id}: split различается внутри группы")
        # Инвариант scenario: вся структура тождественна во всех трёх вариантах,
        # включая исходные сроки заказов. Иначе prediction получит oracle-ответ.
        check(
            variants["road"]["scenario"] == variants["base"]["scenario"]
            and variants["deadline"]["scenario"] == variants["base"]["scenario"],
            f"{pair_id}: scenario различается внутри группы",
        )
        check(variants["base"]["instruction"] == variants["road"]["instruction"], f"{pair_id}: текст base и road различается")
        check(variants["base"]["image"] != variants["road"]["image"], f"{pair_id}: карты base и road совпадают")
        check(variants["base"]["image"] != variants["deadline"]["image"], f"{pair_id}: карты base и deadline совпадают")
        for variant in VARIANTS:
            path = out_dir / variants[variant]["image"]
            if path.exists():
                with open(path, "rb") as handle:
                    image_bytes[variant] = handle.read()
        if {"base", "road", "deadline"} <= set(image_bytes):
            check(image_bytes["base"] == image_bytes["deadline"], f"{pair_id}: base и deadline карты побайтово различаются")
            check(image_bytes["base"] != image_bytes["road"], f"{pair_id}: base и road карты побайтово совпадают")
        if label_edge_ids and {"base", "road", "deadline"} <= set(image_bytes):
            base_path = out_dir / variants["base"]["image"]
            road_path = out_dir / variants["road"]["image"]
            with Image.open(base_path) as img_base, Image.open(road_path) as img_road:
                left = img_base.convert("RGB")
                right = img_road.convert("RGB")
                if left.size != right.size:
                    errors.append(f"{pair_id}: размеры карт base и road различаются")
                else:
                    box = ImageChops.difference(left, right).getbbox()
                    if box is None:
                        errors.append(f"{pair_id}: base и road визуально не различаются")
                    else:
                        area = (box[2] - box[0]) * (box[3] - box[1])
                        if area > 0.10 * left.size[0] * left.size[1]:
                            errors.append(
                                f"{pair_id}: отличия base/road вне оверлея закрытия: bbox={box}"
                            )

    if order_count_violations := [r["id"] for r in rows if not (20 <= len(r["scenario"]["orders"]) <= 30)]:
        errors.append(f"число заказов вне 20–30: {order_count_violations[:3]}")

    if errors:
        print("ОШИБКИ КОНТРАКТА:", file=sys.stderr)
        for error in errors[:30]:
            print("  - " + error, file=sys.stderr)
        raise SystemExit(2)

    variants_count = {v: sum(1 for r in rows if r["variant"] == v) for v in VARIANTS}
    splits_count = {s: sum(1 for r in rows if r["split"] == s) for s in SPLITS}
    districts_count = len({r["district_id"] for r in rows})
    return {
        "rows": len(rows),
        "districts": districts_count,
        "pairs": len(by_pair),
        "variants": variants_count,
        "splits": splits_count,
        "orders_min": min(len(r["scenario"]["orders"]) for r in rows),
        "orders_max": max(len(r["scenario"]["orders"]) for r in rows),
        "couriers_min": min(len(r["scenario"]["vehicles"]) for r in rows),
        "couriers_max": max(len(r["scenario"]["vehicles"]) for r in rows),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("ожидается положительное целое число")
    return number


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="generate.py",
        description=(
            "Генератор синтетического мультимодального набора CDEK. "
            "Создаёт детерминированные PNG-карты и JSONL: по три варианта "
            "(base / road / deadline) на район; split назначается целиком району."
        ),
        epilog=(
            "Контракт строки JSONL:\n"
            "  id, district_id, pair_id, variant, split, image, instruction, target, scenario\n"
            "  target = {closed_edges: [str], deadline_updates: {order_id: минуты}}\n"
            "  scenario = {edges: [{id,u,v,minutes}], orders: [{id,node,earliest,deadline}],\n"
            "              vehicles: [{id,start,end,start_minute}]}\n"
            "Входы модели: image + instruction. target и scenario — разметка,\n"
            "в модель не передаются. Закрытие дороги дано только на карте,\n"
            "изменение срока — только в тексте. Маршруты не вычисляются.\n"
            "scenario тождественно для всех трёх вариантов группы и хранит\n"
            "исходные сроки до изменения (без утечки ответа оракула).\n\n"
            "Примеры:\n"
            "  python3 src/generate.py --help\n"
            "  python3 src/generate.py --out data/demo --districts 12 --seed 7\n"
            "  python3 src/generate.py --out data/demo --validate-only\n"
            "  python3 src/generate.py --out data/labelled_demo --districts 36 "
            "--label-edge-ids --label-canvas-scale 1.5"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--out", default="data/demo", help="каталог вывода (по умолчанию: data/demo)")
    parser.add_argument("--seed", type=int, default=7, help="семя генератора (по умолчанию: 7)")
    parser.add_argument("--districts", type=positive_int, default=12, help="число районов (по умолчанию: 12)")
    parser.add_argument("--orders-min", type=positive_int, default=20, help="мин. число заказов в районе (по умолчанию: 20)")
    parser.add_argument("--orders-max", type=positive_int, default=30, help="макс. число заказов в районе (по умолчанию: 30)")
    parser.add_argument("--couriers-min", type=positive_int, default=2, help="мин. число курьеров (по умолчанию: 2)")
    parser.add_argument("--couriers-max", type=positive_int, default=4, help="макс. число курьеров (по умолчанию: 4)")
    parser.add_argument("--jsonl-name", default="dataset.jsonl", help="имя JSONL-файла (по умолчанию: dataset.jsonl)")
    parser.add_argument("--images-dir", default="images", help="подкаталог PNG относительно --out (по умолчанию: images)")
    parser.add_argument("--manifest-name", default="manifest.json", help="имя файла сводки (по умолчанию: manifest.json)")
    parser.add_argument(
        "--label-edge-ids", action="store_true",
        help="опционально подписывать ID каждого ребра (e01, e02, ...) светло-жёлтой плашкой; "
             "по умолчанию выключено, старые наборы не меняются",
    )
    parser.add_argument(
        "--label-canvas-scale", type=float, default=1.0,
        help="масштаб полотна в режиме подписей ID (1.0..3.0, по умолчанию 1.0; "
             "больше — для плотных карт)",
    )
    parser.add_argument("--validate-only", action="store_true", help="только проверить существующий набор, ничего не писать")
    parser.add_argument("--quiet", action="store_true", help="не печатать сводку")
    args = parser.parse_args(argv)

    if args.orders_min > args.orders_max:
        parser.error("--orders-min не может превышать --orders-max")
    if args.couriers_min > args.couriers_max:
        parser.error("--couriers-min не может превышать --couriers-max")
    if args.couriers_min < 2 or args.couriers_max > 4:
        parser.error("число курьеров должно быть в диапазоне 2–4")
    if args.orders_min < 20 or args.orders_max > 30:
        parser.error("число заказов должно быть в диапазоне 20–30")
    if not 1.0 <= args.label_canvas_scale <= 3.0:
        parser.error("--label-canvas-scale должен быть в диапазоне 1.0..3.0")
    images_dir_name = Path(args.images_dir)
    if images_dir_name.is_absolute() or ".." in images_dir_name.parts:
        parser.error("--images-dir должен быть относительным подкаталогом")
    if Path(args.jsonl_name).name != args.jsonl_name or Path(args.manifest_name).name != args.manifest_name:
        parser.error("имена файлов должны быть без путей")
    return args


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.label_edge_ids:
        set_canvas_scale(args.label_canvas_scale)
    out_dir = Path(args.out).expanduser().resolve()
    jsonl_path = out_dir / args.jsonl_name
    manifest_path = out_dir / args.manifest_name
    images_dir_name = Path(args.images_dir)
    images_dir_abs = out_dir / images_dir_name

    if args.validate_only:
        if not jsonl_path.exists():
            raise SystemExit(f"Нет файла {jsonl_path}")
        with open(jsonl_path, "r", encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        summary = validate_dataset(rows, out_dir, label_edge_ids=args.label_edge_ids)
        print(json.dumps({"jsonl": str(jsonl_path), **summary}, ensure_ascii=False, indent=2))
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir_abs.mkdir(parents=True, exist_ok=True)

    all_rows: List[dict] = []
    metas: List[dict] = []
    for district_index in range(args.districts):
        rows, meta = build_district_rows(
            args.seed, district_index, args.districts, args, images_dir_name, images_dir_abs
        )
        all_rows.extend(rows)
        metas.append(meta)

    with open(jsonl_path, "w", encoding="utf-8", newline="\n") as handle:
        for row in all_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = validate_dataset(all_rows, out_dir, label_edge_ids=args.label_edge_ids)
    manifest = {
        "generator": "src/generate.py",
        "seed": args.seed,
        "districts": args.districts,
        "jsonl": args.jsonl_name,
        "images_dir": args.images_dir,
        "input_fields": ["image", "instruction"],
        "metadata_fields": ["target", "scenario"],
        "variants": list(VARIANTS),
        "variant_semantics": {
            "base": "без изменений",
            "road": "закрытая дорога передана только изображением",
            "deadline": "изменение срока передано только текстом задания",
        },
        "scenario_invariant": "сценарий тождествен для всех трёх вариантов группы и содержит сроки до изменения",
        "edge_id_labels": {
            "enabled": bool(args.label_edge_ids),
            "canvas_scale": args.label_canvas_scale if args.label_edge_ids else 1.0,
            "badge": "светло-жёлтая плашка у одного из концов ребра",
            "prompt_note": (
                "ID ребра читается в плашке; число посередине ребра — минуты; "
                "красный пунктир и крест — закрытие; легенда внизу — не закрытие"
            ),
            "base_road_differ_only_by_closure_overlay": True,
        },
        "summary": summary,
        "per_district": metas,
        "note": "Маршруты и улучшенные пути не вычисляются; target содержит только закрытые рёбра и обновления сроков.",
    }
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")

    if not args.quiet:
        print(
            json.dumps(
                {
                    "out": str(out_dir),
                    "jsonl": str(jsonl_path),
                    "manifest": str(manifest_path),
                    "images_dir": str(images_dir_abs),
                    **summary,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
