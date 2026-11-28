#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Этап 2 (Russia-only OpenStreetMap) оценочный датасет для того же контракта.

Самостоятельный модуль: НЕ изменяет src/generate.py. Переиспользует его
функции отрисовки/контракта (render_map, instruction_text, validate_dataset,
build_orders, build_vehicles), чтобы набор этапа 2 был совместим с этапом 1.

Источник геометрии — небольшие публичные выгрузки OpenStreetMap (OSM XML API,
GeoJSON, JSON Overpass). Никаких реальных заказов, клиентов, адресов или данных
CDEK нет: заказы, курьеры, закрытия и сдвиги сроков синтетические.

Запуск:
    python3 src/osm_stage.py --selftest
    python3 src/osm_stage.py --make-fixture data/osm_demo/fixture/tiny.osm
    python3 src/osm_stage.py --out data/osm_demo --areas <extract.osm> [<area2.geojson> ...]
    python3 src/osm_stage.py --out data/osm_demo --validate-only

Опциональная живая выгрузка (только маленький bbox, кешируется, без bulk):
    python3 src/osm_stage.py --fetch-osm-api --bbox MINLON,MINLAT,MAXLON,MAXLAT \
        --area-id NAME --cache data/osm_demo/raw/NAME.osm --out data/osm_demo ...

ЧЕСТНЫЕ ОГРАНИЧЕНИЯ (подробнее в LIMITATIONS и в manifest):
  * Реальные дороги направленные. directed/oneway-пути ИСКЛЮЧАЮТСЯ; остальные
    считаются двусторонними. Поворотные ограничения не моделируются.
  * Ограничения доступа учитываются только если они явно тегированы.
  * Время проезда — оценка длина/скорость, без трафика и без зависимости от времени.
  * Граф — небольшой связанный срез, не вся сеть; параллельные пути схлопываются.
  * Данные OSM: © OpenStreetMap contributors, лицензия ODbL 1.0.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import re
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

try:
    import generate as synth
except ImportError as exc:  # pragma: no cover
    raise SystemExit("osm_stage.py требует src/generate.py рядом: %s" % exc)


VARIANTS: Tuple[str, str, str] = synth.VARIANTS

ATTRIBUTION = "© OpenStreetMap contributors"
ODbL_URL = "https://opendatacommons.org/licenses/odbl/1-0/"
COPYRIGHT_URL = "https://www.openstreetmap.org/copyright"
OSM_API_URL = "https://api.openstreetmap.org/api/0.6/map"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
USER_AGENT = "cdek-osm-stage/1.0 (local contest dataset; tiny public extracts only)"

# Грубое «только Россия» ограничение: Калининград..Чукотка, Кавказ..Арктика.
RUSSIA_BBOX = (19.0, 41.0, 180.0, 82.0)  # minlon, minlat, maxlon, maxlat

ROAD_HIGHWAYS = {
    "motorway", "motorway_link", "trunk", "trunk_link",
    "primary", "primary_link", "secondary", "secondary_link",
    "tertiary", "tertiary_link", "residential", "unclassified",
    "living_street", "service", "road",
}
DEFAULT_SPEED_KMH = {
    "motorway": 60, "motorway_link": 40, "trunk": 50, "trunk_link": 35,
    "primary": 45, "primary_link": 30, "secondary": 40, "secondary_link": 30,
    "tertiary": 35, "tertiary_link": 25, "residential": 30,
    "living_street": 20, "unclassified": 30, "service": 20, "road": 20,
}
BAD_ACCESS = {"no", "private", "restricted", "customers", "destination"}
DIRECTED_ONEWAY = {"yes", "1", "true", "-1", "reverse"}
MAXSPEED_RE = re.compile(r"\d+")

LIMITATIONS = [
    "Исходная сеть дорог направленная: way с oneway=yes/1/true/-1/reverse ИСКЛЮЧАЮТСЯ; "
    "остальные пути считаются двусторонними; поворотные ограничения и запреты разворота не моделируются.",
    "Доступ: исключаются только ЯВНО тегированные access/motor_vehicle/vehicle="
    "no/private/restricted/customers/destination; некартографированные ограничения неизвестны.",
    "Время: минуты = округлённая длина сегмента / (скорость класса или явный maxspeed); "
    "нет живого трафика, нет зависимости от времени суток, нет реальных измерений проезда.",
    "Заказы, курьеры, временные окна, закрытия рёбер и сдвиги сроков — СИНТЕТИЧЕСКИЕ; "
    "никаких реальных заказов, клиентов, адресов или данных СДЭК.",
    "Граф — небольшой связанный срез вокруг детерминированного стартового узла, не вся сеть; "
    "параллельные way схлопываются до fastest; тупики сохраняются.",
    "Идентификаторы узлов/рёбер назначаются этим импортёром и устойчивы только при том же "
    "hash выгрузки, seed и параметрах; scenario — метаданные, не вход модели.",
    "Данные OSM © OpenStreetMap contributors, лицензия ODbL 1.0; производные PNG/граф "
    "должны сохранять атрибуцию.",
    "Живая выгрузка необязательна и может быть недоступна; поддерживаются офлайн OSM XML, "
    "GeoJSON и Overpass JSON; никакого массового скрапинга и платных сервисов.",
    "Проекция локальная равномерноугольная с сохранением пропорций; геометрия — centerline, "
    "без полос, высот и тротуаров.",
]


# ---------------------------------------------------------------------------
# Утилиты
# ---------------------------------------------------------------------------


def localname(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dlat, dlon = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dlat / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlon / 2.0) ** 2
    return 2.0 * radius * math.asin(min(1.0, math.sqrt(a)))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def node_label(index: int) -> str:
    if index < 26:
        return chr(ord("A") + index)
    return chr(ord("A") + index // 26 - 1) + chr(ord("A") + index % 26)


def way_allowed(tags: Dict[str, str], include_service: bool) -> Tuple[bool, str]:
    highway = (tags.get("highway") or "").strip().lower()
    if highway not in ROAD_HIGHWAYS:
        return False, "highway=%s" % (highway or "-")
    for key in ("access", "motor_vehicle", "vehicle"):
        if (tags.get(key) or "").strip().lower() in BAD_ACCESS:
            return False, "%s=%s" % (key, tags.get(key))
    oneway = (tags.get("oneway") or "").strip().lower()
    if oneway in DIRECTED_ONEWAY:
        return False, "oneway=%s" % oneway
    if highway == "service" and not include_service:
        return False, "service"
    return True, "ok"


def speed_for(tags: Dict[str, str], highway: str) -> Tuple[int, str]:
    raw = (tags.get("maxspeed") or "").strip()
    if raw:
        match = MAXSPEED_RE.search(raw)
        if match:
            value = int(match.group(0))
            if 5 <= value <= 120:
                return value, "maxspeed"
    return DEFAULT_SPEED_KMH.get(highway, 30), "highway-class"


def now_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


# ---------------------------------------------------------------------------
# Импортёры офлайн-форматов
# ---------------------------------------------------------------------------


def parse_osm_xml(path: Path) -> Dict[str, Any]:
    root = ET.parse(str(path)).getroot()
    nodes: Dict[str, Dict[str, float]] = {}
    ways: List[Dict[str, Any]] = []
    bounds: Optional[Dict[str, str]] = None
    for element in root.iter():
        tag = localname(element.tag)
        if tag == "bounds":
            bounds = {k: element.get(k) for k in ("minlat", "minlon", "maxlat", "maxlon")}
        elif tag == "node":
            try:
                nodes[str(element.get("id"))] = {
                    "lat": float(element.get("lat")),
                    "lon": float(element.get("lon")),
                }
            except (TypeError, ValueError):
                continue
        elif tag == "way":
            refs = [
                str(child.get("ref"))
                for child in element
                if localname(child.tag) == "nd" and child.get("ref")
            ]
            tags: Dict[str, str] = {}
            for child in element:
                if localname(child.tag) == "tag" and child.get("k"):
                    tags[child.get("k")] = child.get("v") or ""
            ways.append({"id": str(element.get("id")), "refs": refs, "tags": tags})
    return {
        "kind": "osm-xml",
        "path": str(path),
        "sha256": sha256_file(path),
        "nodes": nodes,
        "ways": ways,
        "bounds": bounds,
        "root_info": {
            k: root.get(k) for k in ("version", "generator", "copyright", "attribution", "license")
        },
        "counts": {"nodes": len(nodes), "ways": len(ways)},
    }


def parse_geojson(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        doc = json.load(handle)
    features = doc.get("features", []) if isinstance(doc, dict) else []
    nodes: Dict[str, Dict[str, float]] = {}
    ways: List[Dict[str, Any]] = []
    seen_coords: Dict[str, str] = {}
    lats: List[float] = []
    lons: List[float] = []
    for index, feature in enumerate(features):
        geometry = feature.get("geometry") or {}
        if geometry.get("type") != "LineString":
            continue
        coords = geometry.get("coordinates") or []
        refs: List[str] = []
        for lon, lat in coords:
            try:
                lon_f, lat_f = float(lon), float(lat)
            except (TypeError, ValueError):
                continue
            key = "%.7f,%.7f" % (lon_f, lat_f)
            if key not in seen_coords:
                node_id = "g%05d" % len(nodes)
                seen_coords[key] = node_id
                nodes[node_id] = {"lat": lat_f, "lon": lon_f}
                lats.append(lat_f)
                lons.append(lon_f)
            refs.append(seen_coords[key])
        props = feature.get("properties") or {}
        tags_src = props.get("tags") if isinstance(props.get("tags"), dict) else props
        tags = {str(k): str(v) for k, v in tags_src.items() if v is not None}
        ways.append({"id": "geo-%05d" % index, "refs": refs, "tags": tags})
    bounds = None
    if lats and lons:
        bounds = {
            "minlat": str(min(lats)), "minlon": str(min(lons)),
            "maxlat": str(max(lats)), "maxlon": str(max(lons)),
        }
    return {
        "kind": "geojson",
        "path": str(path),
        "sha256": sha256_file(path),
        "nodes": nodes,
        "ways": ways,
        "bounds": bounds,
        "root_info": {"generator": "geojson fallback"},
        "counts": {"nodes": len(nodes), "ways": len(ways)},
    }


def parse_overpass_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        doc = json.load(handle)
    elements = doc.get("elements", []) if isinstance(doc, dict) else []
    nodes: Dict[str, Dict[str, float]] = {}
    coord_ids: Dict[str, str] = {}
    lats: List[float] = []
    lons: List[float] = []
    for element in elements:
        if element.get("type") != "node":
            continue
        try:
            lat, lon = float(element["lat"]), float(element["lon"])
        except (KeyError, TypeError, ValueError):
            continue
        node_id = str(element.get("id"))
        nodes[node_id] = {"lat": lat, "lon": lon}
        coord_ids["%.7f,%.7f" % (lon, lat)] = node_id
        lats.append(lat)
        lons.append(lon)
    ways: List[Dict[str, Any]] = []
    for element in elements:
        if element.get("type") != "way":
            continue
        geometry = element.get("geometry") or []
        refs: List[str] = []
        if geometry:
            for point in geometry:
                try:
                    lat, lon = float(point["lat"]), float(point["lon"])
                except (KeyError, TypeError, ValueError):
                    continue
                key = "%.7f,%.7f" % (lon, lat)
                if key not in coord_ids:
                    node_id = "o%05d" % len(nodes)
                    coord_ids[key] = node_id
                    nodes[node_id] = {"lat": lat, "lon": lon}
                    lats.append(lat)
                    lons.append(lon)
                refs.append(coord_ids[key])
        else:
            refs = [str(ref) for ref in (element.get("nodes") or [])]
        tags = {str(k): str(v) for k, v in (element.get("tags") or {}).items() if v is not None}
        ways.append({"id": "way-%s" % element.get("id"), "refs": refs, "tags": tags})
    bounds = None
    if lats and lons:
        bounds = {
            "minlat": str(min(lats)), "minlon": str(min(lons)),
            "maxlat": str(max(lats)), "maxlon": str(max(lons)),
        }
    return {
        "kind": "overpass-json",
        "path": str(path),
        "sha256": sha256_file(path),
        "nodes": nodes,
        "ways": ways,
        "bounds": bounds,
        "root_info": {"generator": "overpass json"},
        "counts": {"nodes": len(nodes), "ways": len(ways)},
    }


def load_raw(path: Path) -> Dict[str, Any]:
    suffix = path.suffix.lower()
    if suffix in (".osm", ".xml"):
        return parse_osm_xml(path)
    if suffix in (".geojson", ".json"):
        with open(path, "r", encoding="utf-8") as handle:
            head = handle.read(200).lstrip()
        if head.startswith("<?xml") or head.startswith("<osm"):
            return parse_osm_xml(path)
        with open(path, "r", encoding="utf-8") as handle:
            doc = json.load(handle)
        if isinstance(doc, dict) and "elements" in doc:
            return parse_overpass_json(path)
        return parse_geojson(path)
    raise ValueError("неизвестный формат выгрузки: %s" % path)


# ---------------------------------------------------------------------------
# Построение графа из дорог OSM
# ---------------------------------------------------------------------------


def build_network(raw: Dict[str, Any], area_id: str, args: argparse.Namespace) -> Dict[str, Any]:
    nodes_osm = raw["nodes"]
    skip: Dict[str, int] = {}
    highway_counts: Dict[str, int] = {}
    raw_edges: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for way in raw["ways"]:
        tags = way["tags"]
        allowed, reason = way_allowed(tags, args.include_service)
        if not allowed:
            skip[reason] = skip.get(reason, 0) + 1
            continue
        highway = (tags.get("highway") or "").strip().lower()
        speed, speed_source = speed_for(tags, highway)
        highway_counts[highway] = highway_counts.get(highway, 0) + 1
        refs = [ref for ref in way["refs"] if ref in nodes_osm]
        for first, second in zip(refs, refs[1:]):
            if first == second:
                continue
            key = (first, second) if first < second else (second, first)
            coord_a, coord_b = nodes_osm[first], nodes_osm[second]
            meters = haversine_m(coord_a["lat"], coord_a["lon"], coord_b["lat"], coord_b["lon"])
            if meters < 1.0:
                continue
            minutes = max(1, min(60, int(round(meters / (speed * 1000.0 / 60.0)))))
            edge = {
                "u": key[0], "v": key[1], "minutes": minutes,
                "meters": round(meters, 1), "highway": highway,
                "speed_kmh": speed, "speed_source": speed_source,
                "osmid": way["id"], "way_name": tags.get("name", ""),
            }
            current = raw_edges.get(key)
            if current is None or minutes < current["minutes"]:
                raw_edges[key] = edge

    adjacency: Dict[str, set] = {}
    for first, second in raw_edges:
        adjacency.setdefault(first, set()).add(second)
        adjacency.setdefault(second, set()).add(first)
    if len(adjacency) < 5:
        raise ValueError("%s: слишком маленький дорожный граф (%d узлов)" % (area_id, len(adjacency)))

    # Старт: максимальная степень, tie-break по id — детерминированно.
    seed = min(adjacency, key=lambda node: (-len(adjacency[node]), node))
    seed_coord = nodes_osm[seed]

    def distance_from_seed(node_id: str) -> float:
        coord = nodes_osm[node_id]
        return haversine_m(
            seed_coord["lat"], seed_coord["lon"], coord["lat"], coord["lon"]
        )

    nearby = sorted(
        (node for node in adjacency if distance_from_seed(node) <= args.crop_radius_m),
        key=lambda node: (distance_from_seed(node), node),
    )
    if seed not in nearby:
        nearby.insert(0, seed)
    selected = nearby[: args.max_nodes]

    def induced(order: Sequence[str]) -> List[Dict[str, Any]]:
        chosen = set(order)
        return [
            edge for key, edge in sorted(raw_edges.items())
            if key[0] in chosen and key[1] in chosen
        ]

    def connected_component(order: Sequence[str]) -> List[str]:
        chosen = set(order)
        seen = {seed}
        frontier = [seed]
        while frontier:
            current = frontier.pop()
            for neighbour in adjacency.get(current, ()):
                if neighbour in chosen and neighbour not in seen:
                    seen.add(neighbour)
                    frontier.append(neighbour)
        return sorted(seen, key=lambda node: (distance_from_seed(node), node))

    selected = connected_component(selected)
    edges = induced(selected)
    while len(edges) > args.max_edges and len(selected) > 6:
        # Удаляем самый дальний узел (список отсортирован по расстоянию).
        selected.pop()
        selected = connected_component(selected)
        edges = induced(selected)
    if len(edges) < 3:
        raise ValueError("%s: после обрезки осталось слишком мало рёбер" % area_id)

    labels = {osm_id: node_label(index) for index, osm_id in enumerate(selected)}
    nodes: List[Dict[str, Any]] = []
    for osm_id in selected:
        coord = nodes_osm[osm_id]
        nodes.append({
            "id": labels[osm_id], "lat": coord["lat"], "lon": coord["lon"],
            "osmid": osm_id,
        })

    # Локальная проекция с сохранением пропорций (север наверх).
    lats = [node["lat"] for node in nodes]
    lons = [node["lon"] for node in nodes]
    if not (RUSSIA_BBOX[0] <= min(lons) and max(lons) <= RUSSIA_BBOX[2]
            and RUSSIA_BBOX[1] <= min(lats) and max(lats) <= RUSSIA_BBOX[3]):
        raise ValueError(
            "%s: выбранный срез вне России: lon=[%.5f, %.5f] lat=[%.5f, %.5f]"
            % (area_id, min(lons), max(lons), min(lats), max(lats))
        )
    lat0 = (min(lats) + max(lats)) / 2.0
    lon0 = (min(lons) + max(lons)) / 2.0
    cosine = math.cos(math.radians(lat0))
    xs = [(lon - lon0) * 111320.0 * cosine for lon in lons]
    ys = [(lat - lat0) * 110540.0 for lat in lats]
    span_x, span_y = max(xs) - min(xs), max(ys) - min(ys)
    usable_w = synth.IMG_W - 2 * synth.MARGIN_X
    usable_h = synth.IMG_H - synth.MARGIN_TOP - synth.MARGIN_BOTTOM
    scale = min(usable_w / max(span_x, 1.0), usable_h / max(span_y, 1.0)) * 0.92
    centre_x, centre_y = (min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0
    for node, x_m, y_m in zip(nodes, xs, ys):
        node["px"] = round(synth.MARGIN_X + usable_w / 2.0 + (x_m - centre_x) * scale, 3)
        node["py"] = round(synth.MARGIN_TOP + usable_h / 2.0 - (y_m - centre_y) * scale, 3)

    edges_out: List[Dict[str, Any]] = []
    for index, edge in enumerate(sorted(edges, key=lambda item: (labels[item["u"]], labels[item["v"]]))):
        edges_out.append({
            "id": "e%02d" % (index + 1),
            "u": labels[edge["u"]], "v": labels[edge["v"]],
            "minutes": edge["minutes"],
            "meters": edge["meters"], "highway": edge["highway"],
            "speed_kmh": edge["speed_kmh"], "speed_source": edge["speed_source"],
            "osmid": edge["osmid"], "way_name": edge["way_name"],
        })
    scenario_edges = [
        {key: edge[key] for key in ("id", "u", "v", "minutes")} for edge in edges_out
    ]
    return {
        "nodes": nodes,
        "edges": edges_out,
        "scenario_edges": scenario_edges,
        "meta": {
            "area_id": area_id,
            "source_kind": raw["kind"],
            "source_sha256": raw["sha256"],
            "source_counts": raw["counts"],
            "way_skip_reasons": dict(sorted(skip.items())),
            "highway_counts": dict(sorted(highway_counts.items())),
            "crop_bbox": {
                "minlat": round(min(lats), 7), "minlon": round(min(lons), 7),
                "maxlat": round(max(lats), 7), "maxlon": round(max(lons), 7),
            },
            "projection_scale_px_per_m": round(scale, 9),
            "nodes_used": len(nodes),
            "edges_used": len(edges_out),
            "speed_model": "length / (maxspeed if plausible else highway-class speed), clamp 1..60 min",
            "undirected_note": "oneway/reverse ways excluded; remaining ways assumed bidirectional",
        },
    }


# ---------------------------------------------------------------------------
# Сборка строк набора
# ---------------------------------------------------------------------------


def choose_edits(rng: random.Random, edges: List[dict], orders: List[dict]) -> Tuple[str, str, int]:
    candidates = sorted(edges, key=lambda edge: (-edge["minutes"], edge["id"]))
    closed_edge = candidates[rng.randrange(max(1, min(4, len(candidates))))]["id"]
    target_order = rng.choice(orders)
    deadline_minutes = max(
        target_order["earliest"] + 60,
        target_order["deadline"] - rng.randint(45, 90),
    )
    return closed_edge, target_order["id"], deadline_minutes


def build_area_rows(
    raw: Dict[str, Any],
    area_id: str,
    area_index: int,
    args: argparse.Namespace,
    images_dir_name: Path,
    images_dir_abs: Path,
) -> Tuple[List[dict], dict]:
    rng = random.Random(args.seed * 100003 + area_index * 7919 + 17)
    district_id = "osm-%s" % area_id
    pair_id = "%s-pair" % district_id
    network = build_network(raw, area_id, args)
    nodes = network["nodes"]
    scenario_edges = network["scenario_edges"]

    orders = synth.build_orders(rng, nodes, rng.randint(args.orders_min, args.orders_max))
    vehicles = synth.build_vehicles(rng, nodes, rng.randint(args.couriers_min, args.couriers_max))
    closed_edge, deadline_order_id, deadline_minutes = choose_edits(rng, scenario_edges, orders)

    rows: List[dict] = []
    for variant in VARIANTS:
        image_file = "%s-%s.png" % (district_id, variant)
        synth.render_map(
            images_dir_abs / image_file, district_id, nodes, scenario_edges,
            orders, vehicles, closed_edge if variant == "road" else None,
            label_edge_ids=args.label_edge_ids,
        )
        rows.append({
            "id": "%s-%s" % (district_id, variant),
            "district_id": district_id,
            "pair_id": pair_id,
            "variant": variant,
            "split": args.split,
            "image": str(images_dir_name / image_file),
            "instruction": synth.instruction_text(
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
                "edges": copy.deepcopy(scenario_edges),
                "orders": copy.deepcopy(orders),
                "vehicles": copy.deepcopy(vehicles),
            },
        })

    meta = dict(network["meta"])
    meta.update({
        "district_id": district_id,
        "split": args.split,
        "orders": len(orders),
        "couriers": len(vehicles),
        "closed_edge": closed_edge,
        "deadline_order": deadline_order_id,
    })
    return rows, meta


# ---------------------------------------------------------------------------
# Опциональная живая выгрузка (только маленький bbox, кеш на диске)
# ---------------------------------------------------------------------------


def validate_bbox(value: str, max_area_deg2: float) -> str:
    parts = value.split(",")
    if len(parts) != 4:
        raise ValueError("--bbox ожидается MINLON,MINLAT,MAXLON,MAXLAT")
    try:
        minlon, minlat, maxlon, maxlat = [float(part) for part in parts]
    except ValueError as exc:
        raise ValueError("--bbox содержит не число: %s" % exc)
    if not (-180 <= minlon < maxlon <= 180 and -90 <= minlat < maxlat <= 90):
        raise ValueError("--bbox имеет некорректный порядок координат")
    if (maxlon - minlon) * (maxlat - minlat) > max_area_deg2:
        raise ValueError(
            "--bbox слишком большой (площадь > %.4f кв. градусов); нужен маленький срез" % max_area_deg2
        )
    if not (RUSSIA_BBOX[0] <= minlon and maxlon <= RUSSIA_BBOX[2]
            and RUSSIA_BBOX[1] <= minlat and maxlat <= RUSSIA_BBOX[3]):
        raise ValueError("--bbox вне России (допуск: %s)" % (RUSSIA_BBOX,))
    return value


def fetch_osm_api(bbox: str, cache_path: Path, timeout: int, max_bytes: int) -> Dict[str, Any]:
    url = OSM_API_URL + "?" + urllib.parse.urlencode({"bbox": bbox})
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = response.read(max_bytes + 1)
    if len(payload) > max_bytes:
        raise ValueError("выгрузка слишком большая (> %d байт); сузьте bbox" % max_bytes)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(payload)
    return {
        "url": url, "retrieved_utc": now_utc(), "bytes": len(payload),
        "path": str(cache_path), "sha256": sha256_file(cache_path),
    }


def fetch_overpass(bbox: str, cache_path: Path, timeout: int, max_bytes: int) -> Dict[str, Any]:
    query = '[out:json][timeout:%d];way["highway"](%s);out geom;' % (min(timeout, 25), bbox)
    payload = urllib.parse.urlencode({"data": query}).encode("utf-8")
    request = urllib.request.Request(
        OVERPASS_URL, data=payload,
        headers={
            "User-Agent": USER_AGENT,
            "Content-Type": "application/x-www-form-urlencoded; charset=utf-8",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read(max_bytes + 1)
    if len(body) > max_bytes:
        raise ValueError("ответ Overpass слишком большой; сузьте bbox")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(body)
    return {
        "url": OVERPASS_URL, "query": query, "retrieved_utc": now_utc(),
        "bytes": len(body), "path": str(cache_path), "sha256": sha256_file(cache_path),
    }


# ---------------------------------------------------------------------------
# Офлайн-фикстура и самотест
# ---------------------------------------------------------------------------


TINY_FIXTURE = """<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6" generator="osm-stage-selftest" copyright="OpenStreetMap and contributors"
     attribution="http://www.openstreetmap.org/copyright"
     license="http://opendatacommons.org/licenses/odbl/1-0/">
 <bounds minlat="55.7500" minlon="37.6170" maxlat="55.7520" maxlon="37.6190"/>
 <node id="1" lat="55.7500" lon="37.6170"/>
 <node id="2" lat="55.7500" lon="37.6180"/>
 <node id="3" lat="55.7500" lon="37.6190"/>
 <node id="4" lat="55.7510" lon="37.6170"/>
 <node id="5" lat="55.7510" lon="37.6180"/>
 <node id="6" lat="55.7510" lon="37.6190"/>
 <node id="7" lat="55.7520" lon="37.6170"/>
 <node id="8" lat="55.7520" lon="37.6180"/>
 <node id="9" lat="55.7520" lon="37.6190"/>
 <way id="101"><nd ref="1"/><nd ref="2"/><nd ref="3"/>
  <tag k="highway" v="residential"/><tag k="name" v="улица Тестовая"/></way>
 <way id="102"><nd ref="4"/><nd ref="5"/><nd ref="6"/>
  <tag k="highway" v="residential"/><tag k="maxspeed" v="20"/></way>
 <way id="103"><nd ref="7"/><nd ref="8"/><nd ref="9"/>
  <tag k="highway" v="tertiary"/></way>
 <way id="104"><nd ref="1"/><nd ref="4"/><nd ref="7"/>
  <tag k="highway" v="primary"/></way>
 <way id="105"><nd ref="2"/><nd ref="5"/><nd ref="8"/>
  <tag k="highway" v="residential"/></way>
 <way id="106"><nd ref="3"/><nd ref="6"/><nd ref="9"/>
  <tag k="highway" v="residential"/></way>
 <way id="201"><nd ref="3"/><nd ref="9"/>
  <tag k="highway" v="residential"/><tag k="oneway" v="yes"/></way>
 <way id="202"><nd ref="1"/><nd ref="2"/>
  <tag k="highway" v="footway"/></way>
 <way id="203"><nd ref="4"/><nd ref="5"/>
  <tag k="highway" v="service"/><tag k="access" v="private"/></way>
</osm>
"""

_FIXTURE_PATH = ""


def fixture_as_geojson() -> Dict[str, Any]:
    raw = parse_osm_xml(Path(_FIXTURE_PATH))
    features = []
    for way in raw["ways"]:
        coordinates = [
            [raw["nodes"][ref]["lon"], raw["nodes"][ref]["lat"]]
            for ref in way["refs"] if ref in raw["nodes"]
        ]
        features.append({
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": coordinates},
            "properties": dict(way["tags"]),
        })
    return {"type": "FeatureCollection", "features": features}


def cmd_selftest(args: argparse.Namespace) -> int:
    global _FIXTURE_PATH
    with tempfile.TemporaryDirectory(prefix="osm-stage-selftest-") as temp:
        temp_dir = Path(temp)
        xml_path = temp_dir / "tiny.osm"
        xml_path.write_text(TINY_FIXTURE, encoding="utf-8")
        _FIXTURE_PATH = str(xml_path)

        raw_xml = parse_osm_xml(xml_path)
        assert raw_xml["counts"] == {"nodes": 9, "ways": 9}, raw_xml["counts"]

        geojson_path = temp_dir / "tiny.geojson"
        geojson_path.write_text(
            json.dumps(fixture_as_geojson(), ensure_ascii=False), encoding="utf-8"
        )
        raw_geo = parse_geojson(geojson_path)
        assert raw_geo["counts"]["ways"] == raw_xml["counts"]["ways"]

        overpass_doc = {"elements": []}
        for node_id, coord in raw_xml["nodes"].items():
            overpass_doc["elements"].append({
                "type": "node", "id": node_id, "lat": coord["lat"], "lon": coord["lon"],
            })
        for way in raw_xml["ways"]:
            overpass_doc["elements"].append({
                "type": "way", "id": way["id"], "nodes": way["refs"], "tags": way["tags"],
            })
        overpass_path = temp_dir / "tiny-overpass.json"
        overpass_path.write_text(json.dumps(overpass_doc, ensure_ascii=False), encoding="utf-8")
        raw_overpass = parse_overpass_json(overpass_path)
        assert raw_overpass["counts"]["ways"] == raw_xml["counts"]["ways"]

        test_args = parse_args([
            "--out", str(temp_dir / "out"), "--areas", str(xml_path),
            "--max-nodes", "40", "--max-edges", "80", "--split", "test",
        ])
        network = build_network(raw_xml, "selftest", test_args)
        skip = network["meta"]["way_skip_reasons"]
        assert skip.get("oneway=yes") == 1, skip
        assert skip.get("highway=footway") == 1, skip
        assert skip.get("access=private") == 1, skip
        assert len(network["nodes"]) >= 5, network["meta"]
        assert len(network["edges"]) >= 6, network["meta"]
        assert all(isinstance(edge["minutes"], int) and edge["minutes"] > 0 for edge in network["edges"])
        assert any(edge["speed_kmh"] == 20 and edge["speed_source"] == "maxspeed"
                   for edge in network["edges"]), network["edges"]
        assert all(
            0 <= node["px"] <= synth.IMG_W and 0 <= node["py"] <= synth.IMG_H
            for node in network["nodes"]
        )

        out_dir = temp_dir / "out"
        images_dir = out_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
        rows, meta = build_area_rows(raw_xml, "selftest", 0, test_args, Path("images"), images_dir)
        assert len(rows) == 3
        summary = synth.validate_dataset(rows, out_dir)
        assert summary["rows"] == 3 and summary["pairs"] == 1
        assert meta["source_kind"] == "osm-xml"
        assert all(row["split"] == "test" for row in rows)

    print(json.dumps({
        "status": "OSM STAGE SELFTEST OK",
        "fixture": {"nodes": 9, "ways": 9},
        "network": {"nodes": len(network["nodes"]), "edges": len(network["edges"])},
        "skip_reasons": skip,
        "dataset": summary,
        "importers_tested": ["osm-xml", "geojson", "overpass-json"],
    }, ensure_ascii=False, indent=2))
    return 0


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
        prog="osm_stage.py",
        description=(
            "Этап 2: оценочный датасет на реальной геометрии дорог OpenStreetMap "
            "(только Россия). Переиспользует контракт src/generate.py: base/road/deadline "
            "на каждую область, split test = holdout вне синтетической обучающей выборки."
        ),
        epilog=(
            "Ограничения: undirected-граф, oneway-пути исключены, время оценочное, "
            "заказы/курьеры синтетические. © OpenStreetMap contributors, ODbL 1.0.\n\n"
            "Примеры:\n"
            "  python3 src/osm_stage.py --selftest\n"
            "  python3 src/osm_stage.py --out data/osm_demo --areas data/osm_demo/raw/a.osm\n"
            "  python3 src/osm_stage.py --out data/osm_demo --validate-only"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--out", default="data/osm_demo", help="каталог вывода")
    parser.add_argument("--areas", nargs="*", default=[], help="локальные .osm/.geojson/.json выгрузки")
    parser.add_argument("--area-id", help="имя области для одной выгрузки (иначе stem файла)")
    parser.add_argument("--seed", type=int, default=7, help="семя (по умолчанию: 7)")
    parser.add_argument("--orders-min", type=positive_int, default=20)
    parser.add_argument("--orders-max", type=positive_int, default=30)
    parser.add_argument("--couriers-min", type=positive_int, default=2)
    parser.add_argument("--couriers-max", type=positive_int, default=4)
    parser.add_argument("--max-nodes", type=positive_int, default=60, help="макс. узлов в срезе")
    parser.add_argument("--max-edges", type=positive_int, default=260, help="макс. рёбер в срезе")
    parser.add_argument("--crop-radius-m", type=float, default=220.0,
                        help="радиус компактного среза вокруг стартового узла в метрах")
    parser.add_argument("--include-service", action="store_true", help="включать service-дороги")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test",
                        help="split всех строк (по умолчанию test = eval holdout)")
    parser.add_argument("--jsonl-name", default="dataset.jsonl")
    parser.add_argument("--images-dir", default="images")
    parser.add_argument("--manifest-name", default="manifest.json")
    parser.add_argument("--attribution-name", default="ATTRIBUTION.txt")
    parser.add_argument("--synthetic-train-ref", default="data/demo/dataset.jsonl",
                        help="ссылка на синтетический набор этапа 1 для декларации holdout")
    parser.add_argument("--fetch-osm-api", action="store_true",
                        help="один маленький запрос к публичному OSM API map")
    parser.add_argument("--fetch-overpass", action="store_true",
                        help="один маленький запрос к публичному Overpass (может быть недоступен)")
    parser.add_argument("--bbox", help="MINLON,MINLAT,MAXLON,MAXLAT для живой выгрузки")
    parser.add_argument("--cache", help="путь кеша выгрузки (по умолчанию <out>/raw/<area-id>.osm)")
    parser.add_argument("--fetch-timeout", type=positive_int, default=30)
    parser.add_argument("--max-fetch-bytes", type=positive_int, default=8 * 1024 * 1024)
    parser.add_argument("--max-fetch-area-deg2", type=float, default=0.01)
    parser.add_argument("--validate-only", action="store_true", help="только проверить набор")
    parser.add_argument("--selftest", action="store_true", help="офлайн-самотест импортёров и контракта")
    parser.add_argument("--make-fixture", help="записать встроенную офлайн-фикстуру OSM XML в путь")
    parser.add_argument(
        "--label-edge-ids", action="store_true",
        help="опционально подписывать ID каждого ребра (e01, e02, ...) светло-жёлтой плашкой",
    )
    parser.add_argument(
        "--label-canvas-scale", type=float, default=1.0,
        help="масштаб полотна в режиме подписей ID (1.0..3.0, по умолчанию 1.0)",
    )
    parser.add_argument("--quiet", action="store_true", help="не печатать сводку")
    args = parser.parse_args(argv)

    if args.orders_min > args.orders_max or not (20 <= args.orders_min and args.orders_max <= 30):
        parser.error("число заказов должно быть в диапазоне 20–30")
    if args.couriers_min > args.couriers_max or not (2 <= args.couriers_min and args.couriers_max <= 4):
        parser.error("число курьеров должно быть в диапазоне 2–4")
    if args.max_nodes < 10 or args.max_edges < 5:
        parser.error("--max-nodes >= 10 и --max-edges >= 5")
    if args.crop_radius_m <= 0:
        parser.error("--crop-radius-m должен быть положительным")
    if not 1.0 <= args.label_canvas_scale <= 3.0:
        parser.error("--label-canvas-scale должен быть в диапазоне 1.0..3.0")
    images_dir = Path(args.images_dir)
    if images_dir.is_absolute() or ".." in images_dir.parts:
        parser.error("--images-dir должен быть относительным подкаталогом")
    for name in (args.jsonl_name, args.manifest_name, args.attribution_name):
        if Path(name).name != name:
            parser.error("имена файлов должны быть без путей")
    if args.fetch_osm_api and args.fetch_overpass:
        parser.error("выберите только один из --fetch-osm-api / --fetch-overpass")
    if args.fetch_osm_api or args.fetch_overpass:
        if not args.bbox:
            parser.error("для живой выгрузки нужен --bbox")
        if not args.area_id:
            parser.error("для живой выгрузки нужен --area-id")
        try:
            validate_bbox(args.bbox, args.max_fetch_area_deg2)
        except ValueError as exc:
            parser.error(str(exc))
    return args


def safe_area_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "-", value).strip("-")
    return cleaned or "area"


def cmd_make_fixture(args: argparse.Namespace) -> int:
    path = Path(args.make_fixture).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(TINY_FIXTURE, encoding="utf-8")
    print(json.dumps({"fixture": str(path), "sha256": sha256_file(path)}, ensure_ascii=False))
    return 0


def cmd_validate_only(args: argparse.Namespace) -> int:
    out_dir = Path(args.out).expanduser().resolve()
    jsonl_path = out_dir / args.jsonl_name
    if not jsonl_path.exists():
        raise SystemExit("Нет файла %s" % jsonl_path)
    with open(jsonl_path, "r", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    manifest_path = out_dir / args.manifest_name
    label_edge_ids = False
    provenance = None
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        labels_info = manifest.get("edge_id_labels") or {}
        label_edge_ids = bool(labels_info.get("enabled", False))
        provenance = {
            "attribution": manifest.get("attribution"),
            "license": manifest.get("license"),
            "sources": manifest.get("sources"),
            "holdout": manifest.get("holdout"),
        }
    summary = synth.validate_dataset(rows, out_dir, label_edge_ids=label_edge_ids)
    print(json.dumps({"jsonl": str(jsonl_path), **summary, "provenance": provenance},
                     ensure_ascii=False, indent=2))
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    out_dir = Path(args.out).expanduser().resolve()
    jsonl_path = out_dir / args.jsonl_name
    manifest_path = out_dir / args.manifest_name
    images_dir_name = Path(args.images_dir)
    images_dir_abs = out_dir / images_dir_name

    area_specs: List[Tuple[str, str, Optional[Dict[str, Any]]]] = []
    for raw_path in args.areas:
        path = Path(raw_path).expanduser().resolve()
        if not path.is_file():
            raise SystemExit("Нет файла выгрузки: %s" % path)
        area_specs.append((safe_area_id(path.stem), str(path), None))

    if args.fetch_osm_api or args.fetch_overpass:
        if args.cache:
            cache_path = Path(args.cache).expanduser().resolve()
        else:
            extension = ".osm" if args.fetch_osm_api else ".json"
            cache_path = out_dir / "raw" / ("%s%s" % (safe_area_id(args.area_id), extension))
        fetch_info = (
            fetch_osm_api(args.bbox, cache_path, args.fetch_timeout, args.max_fetch_bytes)
            if args.fetch_osm_api else
            fetch_overpass(args.bbox, cache_path, args.fetch_timeout, args.max_fetch_bytes)
        )
        if not args.areas:
            area_specs.insert(0, (safe_area_id(args.area_id), str(cache_path), fetch_info))
        else:
            for index, spec in enumerate(area_specs):
                if spec[0] == safe_area_id(args.area_id):
                    area_specs[index] = (spec[0], spec[1], fetch_info)
                    break
            else:
                area_specs.append((safe_area_id(args.area_id), str(cache_path), fetch_info))

    if not area_specs:
        raise SystemExit("Не заданы области: используйте --areas или --fetch-osm-api/--fetch-overpass")

    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir_abs.mkdir(parents=True, exist_ok=True)

    all_rows: List[dict] = []
    metas: List[dict] = []
    used_ids = set()
    for index, (base_id, source_path, fetch_info) in enumerate(area_specs):
        area_id = base_id
        suffix = 2
        while area_id in used_ids:
            area_id = "%s-%d" % (base_id, suffix)
            suffix += 1
        used_ids.add(area_id)
        raw = load_raw(Path(source_path))
        rows, meta = build_area_rows(raw, area_id, index, args, images_dir_name, images_dir_abs)
        meta["source_path"] = source_path
        meta["source_kind"] = raw["kind"]
        meta["source_sha256"] = raw["sha256"]
        if fetch_info:
            meta["fetch"] = fetch_info
        all_rows.extend(rows)
        metas.append(meta)

    with open(jsonl_path, "w", encoding="utf-8", newline="\n") as handle:
        for row in all_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = synth.validate_dataset(all_rows, out_dir, label_edge_ids=args.label_edge_ids)
    manifest = {
        "generator": "src/osm_stage.py",
        "stage": 2,
        "reused_contract": "src/generate.py",
        "source_type": "openstreetmap",
        "country_scope": "Russia only (bbox-enforced; RUSSIA_BBOX=%s)" % (RUSSIA_BBOX,),
        "synthetic_train_reference": args.synthetic_train_ref,
        "holdout": {
            "eval_only": True,
            "split": args.split,
            "disjoint_from_synthetic_training": True,
            "note": (
                "Геометрия дорог взята из OSM и не присутствует в синтетическом обучении этапа 1; "
                "события сгенерированы независимым seed. Имена/ID узлов назначены импортёром."
            ),
        },
        "attribution": ATTRIBUTION,
        "license": "ODbL 1.0",
        "license_url": ODbL_URL,
        "copyright_url": COPYRIGHT_URL,
        "derived_work": (
            "Производная работа: граф дорог, PNG-карты и синтетические события. "
            "Не содержит реальных заказов, клиентов или данных СДЭК."
        ),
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
        "limitations": LIMITATIONS,
        "parameters": {
            "seed": args.seed, "split": args.split,
            "orders_min": args.orders_min, "orders_max": args.orders_max,
            "couriers_min": args.couriers_min, "couriers_max": args.couriers_max,
            "max_nodes": args.max_nodes, "max_edges": args.max_edges,
            "crop_radius_m": args.crop_radius_m,
            "include_service": bool(args.include_service),
            "label_edge_ids": bool(args.label_edge_ids),
            "label_canvas_scale": args.label_canvas_scale if args.label_edge_ids else 1.0,
        },
        "sources": metas,
        "summary": summary,
        "per_area": [
            {key: meta[key] for key in (
                "district_id", "split", "nodes_used", "edges_used",
                "orders", "couriers", "source_kind", "source_sha256",
            )} for meta in metas
        ],
        "note": (
            "Маршруты и улучшенные пути не вычисляются; target содержит только закрытые рёбра "
            "и обновления сроков. Данные OSM © OpenStreetMap contributors, ODbL 1.0."
        ),
    }
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")

    attribution_path = out_dir / args.attribution_name
    attribution_lines = [
        "Stage-2 evaluation dataset derived from OpenStreetMap data.",
        "Attribution: " + ATTRIBUTION,
        "License: Open Database License (ODbL) 1.0 - " + ODbL_URL,
        "Copyright notice: " + COPYRIGHT_URL,
        "",
        "Sources (sha256 of the exact extract used):",
    ]
    for meta in metas:
        attribution_lines.append(
            "  - %s: %s (%s)" % (
                meta.get("district_id"), meta.get("source_path"), meta.get("source_sha256")
            )
        )
        if meta.get("fetch"):
            attribution_lines.append("    fetched: %s" % meta["fetch"].get("url"))
    attribution_lines.extend(["", "Limitations:", ""])
    attribution_lines.extend("  - " + item for item in LIMITATIONS)
    attribution_path.write_text("\n".join(attribution_lines) + "\n", encoding="utf-8")

    if not args.quiet:
        print(json.dumps({
            "out": str(out_dir), "jsonl": str(jsonl_path),
            "manifest": str(manifest_path), "attribution": str(attribution_path),
            **summary,
        }, ensure_ascii=False, indent=2))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.label_edge_ids:
        synth.set_canvas_scale(args.label_canvas_scale)
    if args.selftest:
        return cmd_selftest(args)
    if args.make_fixture:
        return cmd_make_fixture(args)
    if args.validate_only:
        return cmd_validate_only(args)
    try:
        return cmd_generate(args)
    except (ValueError, OSError, urllib.error.URLError) as exc:
        sys.stderr.write("osm_stage.py: error: %s\n" % exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
