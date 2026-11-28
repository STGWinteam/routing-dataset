#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Детерминированный генератор адаптивного набора (этап 2, CDEK).

Переиспользует src/generate.py (кандидаты, отрисовка, контракт), src/routing.py
и helper-функции src/stress_stage.py. Не выполняет модели и не читает results/.

ДВА НЕЗАВИСИМЫХ ОСИ в диагностике каждого кандидата:
  1) визуальная сложность: короткое ребро / близкие альтернативы / слабый красный
     сигнал / разветвление концов / близость к легенде;
  2) практический эффект: пропущенные заказы под truth, разрывы, выполнимость
     gold-переплана, дельта времени.
Их пересечение и компромисс считаются отдельно (2x2 по медианам пула).

Кандидат отбирается только если эффект под truth реально проверен: базовый план
выполним, тот же план под закрытием ТОЛЬКО этого ребра имеет пропуск, gold-план
под тем же truth выполним. targeted и random берутся равным числом из ОДНОГО
пула; final — независимый случайный розыгрыш из отдельного пула, который не
использовался при отборе. Для каждой выбранной группы записывается соседнее
ребро, которое могло бы разделить ту же самую базовую карту с перенесённой
красной меткой; второй PNG и отдельный бенчмарк НЕ создаются.

Запуск:
  python3 src/adaptive_stage.py --profile gen2
  python3 src/adaptive_stage.py --profile gen2 --validate-only
  python3 src/adaptive_stage.py --profile gen3 --seed 7331 --seed2 9127
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

try:
    import generate
    import routing  # noqa: F401  (используется через stress)
    import stress_stage as stress
except ImportError as exc:  # pragma: no cover
    raise SystemExit("adaptive_stage.py требует generate.py, routing.py, stress_stage.py: %s" % exc)

try:
    from PIL import Image
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Нужен Pillow") from exc
try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

VARIANTS = generate.VARIANTS
FEATURES: Tuple[str, ...] = (
    "short_edge", "weak_red_signal", "label_crowding",
    "branch_ambiguity", "legend_proximity",
)
WEIGHTS = {
    "short_edge": 0.28, "weak_red_signal": 0.27, "label_crowding": 0.18,
    "branch_ambiguity": 0.15, "legend_proximity": 0.12,
}
FEATURE_KEYS = {
    "short_edge": "edge_px_length",
    "weak_red_signal": "strong_red_pixels_above_legend",
    "label_crowding": "nearby_minute_labels_60px",
    "branch_ambiguity": "endpoint_branch_degree_sum",
    "legend_proximity": "legend_proximity_px",
}
SLACK_MIN_MINUTES = 60
SLACK_MAX_MINUTES = 180
PROFILE_DIRS = {
    "gen2": {"train": "train_gen2", "dev": "dev", "final": "final"},
    "gen3": {"train": "train_gen3", "dev": "dev_gen3", "final": "final_gen3"},
}

METHODOLOGY = (
    "Bounded candidate pool from generate.py; TWO independent axes recorded per evaluated edge: "
    "visual difficulty (five measurable features) and practical effect (missed orders under the "
    "actual closed edge, gold replan feasibility, travel delta). Overlap and trade-off of the "
    "axes are counted pool-wide by medians. Qualifying candidates additionally require that the "
    "base plan is feasible, the SAME plan under truth misses >=1 order, and gold replan under the "
    "SAME truth is feasible. Targeted and random arms have equal size and come from the SAME pool; "
    "final is an independent random draw from a separate pool never used for selection. Diagnosed "
    "visual failures are used only as feature classes; no old test row is reused. One adjacent "
    "alternative edge is recorded per selected group as an optional same-base-map diagnostic."
)
NO_MODEL_CLAIMS = (
    "No model inference, training or MLX execution was performed. No causal claim about Qwen or "
    "any VLM is made: a matched training arm is required before such a claim. All plans come "
    "from the deterministic greedy heuristic in routing.py, not proven optima. The alternate-mark "
    "same-district comparison is only RECORDED, not rendered or evaluated."
)


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("ожидается положительное целое число")
    return number


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="adaptive_stage.py",
        description="Детерминированный адаптивный генератор CDEK: targeted vs random из одного пула.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--out-root", default="data/adaptive", help="корень вывода (по умолчанию data/adaptive)")
    p.add_argument("--profile", choices=("gen2", "gen3"), default="gen2")
    p.add_argument("--seed", type=int, default=7331, help="семя основного пула")
    p.add_argument("--seed2", type=int, default=9127, help="второе семя: независимый final-пул / gen3")
    p.add_argument("--pool-size", type=positive_int, default=80)
    p.add_argument("--final-pool-size", type=positive_int, default=40)
    p.add_argument("--edges-per-district", type=positive_int, default=6)
    p.add_argument("--train-targeted", type=positive_int, default=12)
    p.add_argument("--train-random", type=positive_int, default=12)
    p.add_argument("--dev-targeted", type=positive_int, default=3)
    p.add_argument("--dev-random", type=positive_int, default=3)
    p.add_argument("--final-count", type=positive_int, default=10)
    p.add_argument("--canvas-scale", type=float, default=1.5)
    p.add_argument("--orders-min", type=positive_int, default=20)
    p.add_argument("--orders-max", type=positive_int, default=30)
    p.add_argument("--couriers-min", type=positive_int, default=2)
    p.add_argument("--couriers-max", type=positive_int, default=4)
    p.add_argument("--validate-only", action="store_true", help="только проверить уже созданные наборы")
    p.add_argument("--quiet", action="store_true", help="не печатать сводку")
    args = p.parse_args(argv)
    if args.train_targeted != args.train_random:
        p.error("targeted и random train-группы должны быть равного размера")
    if not (1.0 <= args.canvas_scale <= 3.0):
        p.error("--canvas-scale должен быть в диапазоне 1.0..3.0")
    if not (20 <= args.orders_min <= args.orders_max <= 30):
        p.error("число заказов должно быть в диапазоне 20–30")
    if not (2 <= args.couriers_min <= args.couriers_max <= 4):
        p.error("число курьеров должно быть в диапазоне 2–4")
    if args.pool_size < args.train_targeted + args.train_random + args.dev_targeted + args.dev_random:
        p.error("--pool-size слишком мал для запрошенных групп")
    if args.final_pool_size < args.final_count:
        p.error("--final-pool-size слишком мал")
    return args


def gen_args(args: argparse.Namespace) -> argparse.Namespace:
    """Конфигурация, совместимая с generate.build_district_rows."""
    return argparse.Namespace(
        orders_min=args.orders_min, orders_max=args.orders_max,
        couriers_min=args.couriers_min, couriers_max=args.couriers_max,
        label_edge_ids=True,
    )


def replay_nodes(seed: int, idx: int) -> List[dict]:
    """Та же последовательность rng, что в generate.build_district_rows."""
    rng = random.Random(seed * 100003 + idx * 7919 + 17)
    cols = rng.randint(4, 5)
    rows = rng.randint(4, 5)
    nodes, _ = generate.build_graph(rng, cols, rows)
    return nodes


def red_pixels_above_legend(path: Path, canvas_scale: float) -> int:
    cut = int(round(756.0 * canvas_scale))
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        if np is not None:
            arr = np.asarray(rgb)[:cut]
            mask = ((arr[:, :, 0] > 180) & (arr[:, :, 1] < 80) & (arr[:, :, 2] < 90))
            return int(mask.sum())
        width, height = rgb.size
        px = rgb.load()
        return sum(
            1 for y in range(min(cut, height)) for x in range(width)
            if px[x, y][0] > 180 and px[x, y][1] < 80 and px[x, y][2] < 90
        )


def edge_features(nodes: Sequence[dict], edges: Sequence[dict], edge: dict,
                  red_count: int, canvas_scale: float) -> Dict[str, float]:
    pos = {n["id"]: (n["px"], n["py"]) for n in nodes}
    p1, p2 = pos[edge["u"]], pos[edge["v"]]
    length = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    mx, my = (p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0
    degree: Counter = Counter()
    for item in edges:
        degree[item["u"]] += 1
        degree[item["v"]] += 1
    nearby = 0
    radius = 60.0 * canvas_scale
    for item in edges:
        if item["id"] == edge["id"]:
            continue
        a, b = pos[item["u"]], pos[item["v"]]
        ex, ey = (a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0
        if math.hypot(ex - mx, ey - my) <= radius:
            nearby += 1
    return {
        "edge_px_length": round(length, 3),
        "strong_red_pixels_above_legend": int(red_count),
        "nearby_minute_labels_60px": int(nearby),
        "endpoint_branch_degree_sum": int(degree[edge["u"]] + degree[edge["v"]]),
        "legend_proximity_px": round(max(0.0, 756.0 * canvas_scale - my), 3),
    }


def effect_features(original: dict, gold: dict, gold_plan: dict,
                    base_plan: dict) -> Dict[str, Any]:
    missed = len(original["missed_windows"]) + len(original["unreached_orders"])
    connected = len(original["disconnected_legs"])
    before = sum(r["timeline"]["total_travel_minutes"] for r in base_plan["routes"])
    after = sum(r["timeline"]["total_travel_minutes"] for r in gold_plan["routes"])
    return {
        "missed_orders_under_truth": int(missed),
        "disconnected_legs_under_truth": int(connected),
        "gold_replan_feasible": bool(gold["status"] == "feasible"),
        "gold_all_served": bool(gold["orders_served"] == gold["orders_total"]),
        "replan_travel_delta_minutes": round(after - before, 3),
    }


def candidate_key(rec: dict) -> Tuple[int, int, str]:
    return (rec["seed"], rec["idx"], rec["edge_id"])


def alternative_adjacent(chosen: dict, edges: Sequence[dict],
                         effects: Dict[str, dict]) -> Optional[dict]:
    u, v = chosen["u"], chosen["v"]
    adjacent = [
        e for e in edges
        if e["id"] != chosen["edge_id"] and (e["u"] in (u, v) or e["v"] in (u, v))
    ]
    if not adjacent:
        return None
    alt = sorted(adjacent, key=lambda e: (abs(e["minutes"] - chosen["minutes"]), e["id"]))[0]
    shared = alt["u"] if alt["u"] in (u, v) else alt["v"]
    return {
        "edge_id": alt["id"],
        "shares_node": shared,
        "same_base_map": True,
        "effect_if_mark_moved": effects.get(alt["id"]),
        "note": "Записано как диагностика: тот же базовый PNG можно было бы использовать с перенесённой меткой; второй PNG и отдельный бенчмарк не создавались.",
    }


def build_pool(seed: int, pool_size: int, args: argparse.Namespace,
               tmp_abs: Path, tag: str) -> Tuple[List[dict], Dict[str, int], List[dict]]:
    config = gen_args(args)
    records: List[dict] = []
    diagnostics: List[dict] = []
    rejected: Counter = Counter()
    for idx in range(pool_size):
        rows, _ = generate.build_district_rows(
            seed, idx, 1000, config, Path("images"), tmp_abs
        )
        base = rows[0]
        nodes = replay_nodes(seed, idx)
        # Те же окна, что в stress_stage: без сжатия одно закрытие почти никогда
        # не даёт пропущенного заказа. Сжимаем детерминированно для ВСЕХ вариантов.
        tighten = random.Random(seed * 1000003 + idx * 104729 + 60)
        tight_orders = [
            dict(order, deadline=order["earliest"] + tighten.randint(
                SLACK_MIN_MINUTES, SLACK_MAX_MINUTES
            ))
            for order in base["scenario"]["orders"]
        ]
        for row in rows:
            row["scenario"]["orders"] = copy.deepcopy(tight_orders)
        tightened = next(
            (order for order in sorted(
                tight_orders, key=lambda o: (o["deadline"] - o["earliest"], o["id"])
            ) if order["deadline"] - order["earliest"] >= SLACK_MIN_MINUTES + 5),
            None,
        )
        if tightened is not None:
            changed_deadline = tightened["deadline"] - 20
            for row in rows:
                if row["variant"] == "deadline":
                    row["target"] = {
                        "closed_edges": [],
                        "deadline_updates": {tightened["id"]: changed_deadline},
                    }
                    row["instruction"] = generate.instruction_text(
                        (tightened["id"], changed_deadline), label_edge_ids=True
                    )
        base_plan = stress.plan(base, stress.edits(None))
        if base_plan["status"] != "feasible":
            rejected["base_plan_infeasible"] += 1
            continue
        edges = sorted(base["scenario"]["edges"], key=lambda e: e["id"])[:args.edges_per_district]
        local: List[dict] = []
        effects: Dict[str, dict] = {}
        for edge in edges:
            truth = stress.edits({"closed_edges": [edge["id"]]})
            original = stress.evaluate(base_plan, base, truth)
            gold_plan = stress.plan(base, truth)
            gold = stress.evaluate(gold_plan, base, truth)
            effect = effect_features(original, gold, gold_plan, base_plan)
            probe = tmp_abs / ("probe-%s-%d-%s.png" % (tag, idx, edge["id"]))
            generate.render_map(
                probe, base["district_id"], nodes, base["scenario"]["edges"],
                base["scenario"]["orders"], base["scenario"]["vehicles"],
                edge["id"], label_edge_ids=True,
            )
            item = {
                "seed": seed, "idx": idx, "edge_id": edge["id"],
                "u": edge["u"], "v": edge["v"], "minutes": edge["minutes"],
                "features": edge_features(
                    nodes, base["scenario"]["edges"], edge,
                    red_pixels_above_legend(probe, args.canvas_scale), args.canvas_scale,
                ),
                "effect": effect,
                "original_plan_under_truth": stress.ev_stats(original),
                "gold_replan_under_truth": stress.ev_stats(gold),
                "qualified": bool(
                    effect["gold_replan_feasible"] and effect["gold_all_served"]
                    and effect["missed_orders_under_truth"] >= 1
                ),
            }
            local.append(item)
            diagnostics.append(item)
            effects[edge["id"]] = effect
            if not item["qualified"]:
                rejected["edge_not_qualified"] += 1
        qualified = [item for item in local if item["qualified"]]
        if not qualified:
            rejected["district_no_qualified_edge"] += 1
            continue
        rng = random.Random(seed * 1000003 + idx * 7919 + 5)
        chosen = rng.choice(qualified)
        chosen["rows"] = copy.deepcopy(rows)
        chosen["nodes"] = nodes
        chosen["alternative"] = alternative_adjacent(chosen, base["scenario"]["edges"], effects)
        records.append(chosen)
    return records, dict(rejected), diagnostics


def _normalize(values: Sequence[float]) -> List[float]:
    if not values:
        return []
    lo, hi = min(values), max(values)
    if hi == lo:
        return [0.5 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


def grade_axes(items: List[dict]) -> None:
    """Обе оси считаются по всему пулу; медианы потом задают 2x2-классы."""
    if not items:
        return
    raw: Dict[str, List[float]] = {f: [] for f in FEATURES}
    for item in items:
        ft = item["features"]
        raw["short_edge"].append(-ft["edge_px_length"])
        raw["weak_red_signal"].append(-ft["strong_red_pixels_above_legend"])
        raw["label_crowding"].append(ft["nearby_minute_labels_60px"])
        raw["branch_ambiguity"].append(ft["endpoint_branch_degree_sum"])
        raw["legend_proximity"].append(-ft["legend_proximity_px"])
    for feature in FEATURES:
        values = _normalize(raw[feature])
        for item, value in zip(items, values):
            item["hard_" + feature] = value
    missed_raw = [
        i["effect"]["missed_orders_under_truth"] + i["effect"]["disconnected_legs_under_truth"]
        for i in items
    ]
    missed_norm = _normalize(missed_raw)
    for index, item in enumerate(items):
        item["visual_score"] = round(
            sum(WEIGHTS[f] * item["hard_" + f] for f in FEATURES), 6
        )
        item["failure_class"] = max(FEATURES, key=lambda f: (item["hard_" + f], f))
        gold = 1.0 if item["effect"]["gold_replan_feasible"] and item["effect"]["gold_all_served"] else 0.0
        item["effect_score"] = round(0.7 * missed_norm[index] + 0.3 * gold, 6)
        item["selection_score"] = round(
            0.65 * item["visual_score"] + 0.35 * item["effect_score"], 6
        )


def axis_counts(items: List[dict]) -> Dict[str, Any]:
    visuals = [i["visual_score"] for i in items]
    effects = [i["effect_score"] for i in items]
    vmed = sorted(visuals)[len(visuals) // 2] if visuals else 0.0
    emed = sorted(effects)[len(effects) // 2] if effects else 0.0
    counts: Counter = Counter()
    for item in items:
        vh = item["visual_score"] >= vmed
        eh = item["effect_score"] >= emed
        if vh and eh:
            counts["both_high"] += 1
        elif vh:
            counts["visual_only"] += 1
        elif eh:
            counts["effect_only"] += 1
        else:
            counts["both_low"] += 1
    return {
        "n": len(items),
        "visual_median": round(vmed, 4),
        "effect_median": round(emed, 4),
        "both_high": counts["both_high"],
        "visual_only": counts["visual_only"],
        "effect_only": counts["effect_only"],
        "both_low": counts["both_low"],
        "overlap_both_high": counts["both_high"],
        "tradeoff": counts["visual_only"] + counts["effect_only"],
    }


def axis_classes(items: List[dict], summary: Dict[str, Any]) -> Counter:
    counts: Counter = Counter()
    for item in items:
        vh = item["visual_score"] >= summary["visual_median"]
        eh = item["effect_score"] >= summary["effect_median"]
        counts["both_high" if vh and eh else "visual_only" if vh else "effect_only" if eh else "both_low"] += 1
    return counts


def select_targeted(records: List[dict], count: int, rng: random.Random,
                    used: set) -> List[dict]:
    available = [r for r in records if candidate_key(r) not in used]
    by_class: Dict[str, List[dict]] = defaultdict(list)
    for rec in available:
        by_class[rec["failure_class"]].append(rec)
    for cls in by_class:
        by_class[cls].sort(key=lambda r: (-r["selection_score"], candidate_key(r)))
    classes = [c for c in FEATURES if by_class.get(c)]
    chosen: List[dict] = []
    while len(chosen) < count and classes:
        progressed = False
        for cls in list(classes):
            if len(chosen) >= count:
                break
            if by_class[cls]:
                chosen.append(by_class[cls].pop(0))
                progressed = True
            else:
                classes.remove(cls)
        if not progressed:
            break
    for rec in chosen:
        used.add(candidate_key(rec))
    return chosen


def select_random(records: List[dict], count: int, rng: random.Random,
                  used: set) -> List[dict]:
    available = [r for r in records if candidate_key(r) not in used]
    rng.shuffle(available)
    chosen = available[:count]
    if len(chosen) < count:
        raise ValueError("пул слишком мал для запрошенной случайной группы")
    for rec in chosen:
        used.add(candidate_key(rec))
    return chosen


def summarize_features(records: List[dict]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for feature in FEATURES:
        values = [r["features"][FEATURE_KEYS[feature]] for r in records]
        out[feature] = {
            "mean": round(sum(values) / len(values), 3) if values else 0.0,
            "min": round(min(values), 3) if values else 0.0,
            "max": round(max(values), 3) if values else 0.0,
        }
    return out


def summarize_routing(records: List[dict]) -> Dict[str, Any]:
    originals = [r["effect"] for r in records]
    deltas = [r["effect"]["replan_travel_delta_minutes"] for r in records]
    return {
        "groups": len(records),
        "original_with_missed_windows": sum(1 for e in originals if e["missed_orders_under_truth"]),
        "original_with_disconnected": sum(1 for e in originals if e["disconnected_legs_under_truth"]),
        "missed_orders_total": sum(e["missed_orders_under_truth"] for e in originals),
        "gold_feasible_groups": sum(1 for e in originals if e["gold_replan_feasible"]),
        "gold_all_served_groups": sum(1 for e in originals if e["gold_all_served"]),
        "mean_replan_travel_delta_minutes": round(sum(deltas) / len(deltas), 3) if deltas else 0.0,
        "verified_on_actual_closed_edge_only": True,
    }


def write_split(pairs: List[Tuple[dict, str]], out_dir: Path, split: str,
                id_prefix: str, args: argparse.Namespace, pool_seed: int,
                pool_size: int, rej: Dict[str, int], selection_used_hardness: bool,
                wall_seconds: float, axis_summary: Dict[str, Any]) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir_name = Path("images")
    images_dir_abs = out_dir / images_dir_name
    images_dir_abs.mkdir(parents=True, exist_ok=True)
    all_rows: List[dict] = []
    per_group: List[dict] = []
    for number, (rec, arm) in enumerate(pairs, start=1):
        district_id = "%s-%03d" % (id_prefix, number)
        rows = copy.deepcopy(rec["rows"])
        closed = rec["edge_id"]
        scenario = rows[0]["scenario"]
        for row in rows:
            row["district_id"] = district_id
            row["pair_id"] = district_id + "-pair"
            row["id"] = "%s-%s" % (district_id, row["variant"])
            row["split"] = split
            if row["variant"] == "road":
                row["target"] = {"closed_edges": [closed], "deadline_updates": {}}
            image_file = "%s-%s.png" % (district_id, row["variant"])
            generate.render_map(
                images_dir_abs / image_file, district_id, rec["nodes"],
                scenario["edges"], scenario["orders"], scenario["vehicles"],
                closed if row["variant"] == "road" else None,
                label_edge_ids=True,
            )
            row["image"] = str(images_dir_name / image_file)
        all_rows.extend(rows)
        per_group.append({
            "id": district_id, "arm": arm, "seed": rec["seed"],
            "candidate_index": rec["idx"], "closed_edge": closed,
            "failure_class": rec["failure_class"],
            "visual_score": rec["visual_score"],
            "effect_score": rec["effect_score"],
            "selection_score": rec["selection_score"],
            "axis_class": (
                "both_high" if rec["visual_score"] >= axis_summary["visual_median"]
                and rec["effect_score"] >= axis_summary["effect_median"]
                else "visual_only" if rec["visual_score"] >= axis_summary["visual_median"]
                else "effect_only" if rec["effect_score"] >= axis_summary["effect_median"]
                else "both_low"
            ),
            "features": rec["features"],
            "effect": rec["effect"],
            "original_plan_under_truth": rec["original_plan_under_truth"],
            "gold_replan_under_truth": rec["gold_replan_under_truth"],
            "alternative_mark_diagnostic": rec.get("alternative"),
        })
    jsonl_path = out_dir / "dataset.jsonl"
    with open(jsonl_path, "w", encoding="utf-8", newline="\n") as handle:
        for row in all_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = generate.validate_dataset(all_rows, out_dir, label_edge_ids=True)
    arms = Counter(arm for _, arm in pairs)
    manifest = {
        "generator": "src/adaptive_stage.py",
        "profile": args.profile,
        "split": split,
        "seed": args.seed, "seed2": args.seed2,
        "candidate_pool": {"seed": pool_seed, "size": pool_size,
                           "selection_used_hardness": selection_used_hardness},
        "reuse": {
            "candidates_and_contract": "src/generate.py",
            "routing": "src/routing.py",
            "routing_helpers": "src/stress_stage.py",
        },
        "arms": dict(arms),
        "methodology": METHODOLOGY,
        "no_model_claims": NO_MODEL_CLAIMS,
        "label_edge_ids": {"enabled": True, "canvas_scale": args.canvas_scale},
        "two_axis_diagnostics": axis_summary,
        "alternative_mark_diagnostic": {
            "recorded": True, "rerendered": False,
            "note": "Соседнее ребро записано в per_group; второй PNG и отдельный бенчмарк не создавались.",
        },
        "per_group": per_group,
        "summary": summary,
        "note": "Triplet base/road/deadline intact; scenario identical within group; closure is the only base/road visual difference.",
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    by_arm: Dict[str, List[dict]] = defaultdict(list)
    for rec, arm in pairs:
        by_arm[arm].append(rec)
    stats = {
        "split": split,
        "arm_counts": dict(arms),
        "pool": {"seed": pool_seed, "size": pool_size,
                 "selection_used_hardness": selection_used_hardness},
        "axis_overlap_tradeoff_pool": axis_summary,
        "axis_overlap_tradeoff_by_arm": {
            arm: dict(axis_classes(items, axis_summary)) for arm, items in by_arm.items()
        },
        "realized_features": {arm: summarize_features(items) for arm, items in by_arm.items()},
        "failure_class_counts": {
            arm: dict(Counter(r["failure_class"] for r in items))
            for arm, items in by_arm.items()
        },
        "routing_effect": {arm: summarize_routing(items) for arm, items in by_arm.items()},
        "rejections": rej,
        "wall_seconds": wall_seconds,
        "counts": {"rows": len(all_rows), "groups": len(pairs),
                   "train_targeted": args.train_targeted, "train_random": args.train_random},
        "no_model_claims": NO_MODEL_CLAIMS,
    }
    with open(out_dir / "selection_stats.json", "w", encoding="utf-8", newline="\n") as handle:
        json.dump(stats, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    return {"dir": str(out_dir), "jsonl": str(jsonl_path),
            "arms": dict(arms), "summary": summary, "stats": stats}


def validate_only(args: argparse.Namespace) -> int:
    root = Path(args.out_root).expanduser().resolve()
    dirs = PROFILE_DIRS[args.profile]
    report = {}
    for key in ("train", "dev", "final"):
        folder = root / dirs[key]
        jsonl = folder / "dataset.jsonl"
        if not jsonl.exists():
            raise SystemExit("Нет файла %s" % jsonl)
        with open(jsonl, "r", encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        manifest_path = folder / "manifest.json"
        label_mode = True
        if manifest_path.exists():
            with open(manifest_path, "r", encoding="utf-8") as handle:
                label_mode = bool(json.load(handle).get("label_edge_ids", {}).get("enabled", True))
        report[key] = generate.validate_dataset(rows, folder, label_edge_ids=label_mode)
    print(json.dumps({"validate_only": True, "profile": args.profile, "report": report},
                     ensure_ascii=False, indent=2))
    return 0


def run(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    import tempfile

    root = Path(args.out_root).expanduser().resolve()
    dirs = PROFILE_DIRS[args.profile]
    generate.set_canvas_scale(args.canvas_scale)
    final_seed = args.seed2
    report: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="adaptive-stage-") as temp:
        tmp_abs = Path(temp)
        main_pool, main_rej, main_diag = build_pool(
            args.seed, args.pool_size, args, tmp_abs, "main"
        )
        grade_axes(main_diag)
        grade_axes(main_pool)
        main_axis = axis_counts(main_diag)
        final_pool, final_rej, final_diag = build_pool(
            final_seed, args.final_pool_size, args, tmp_abs, "final"
        )
        grade_axes(final_diag)
        grade_axes(final_pool)
        final_axis = axis_counts(final_diag)
        used: set = set()
        main_rng = random.Random(args.seed * 104729 + 17)
        targeted = select_targeted(main_pool, args.train_targeted, main_rng, used)
        random_train = select_random(main_pool, args.train_random, main_rng, used)
        targeted_dev = select_targeted(main_pool, args.dev_targeted, main_rng, used)
        random_dev = select_random(main_pool, args.dev_random, main_rng, used)
        final_rng = random.Random(final_seed * 31337 + 7)
        final_rows = select_random(final_pool, args.final_count, final_rng, set())
        elapsed = time.perf_counter() - started
        train_pairs = [(r, "targeted") for r in targeted] + [(r, "random") for r in random_train]
        dev_pairs = [(r, "targeted") for r in targeted_dev] + [(r, "random") for r in random_dev]
        final_pairs = [(r, "final_random") for r in final_rows]
        report["train_gen2" if args.profile == "gen2" else "train_gen3"] = write_split(
            train_pairs, root / dirs["train"], "train",
            "adaptive-%s-t" % args.profile, args, args.seed, args.pool_size,
            main_rej, True, elapsed, main_axis,
        )
        report["dev"] = write_split(
            dev_pairs, root / dirs["dev"], "val",
            "adaptive-%s-v" % args.profile, args, args.seed, args.pool_size,
            main_rej, True, elapsed, main_axis,
        )
        report["final"] = write_split(
            final_pairs, root / dirs["final"], "test",
            "adaptive-%s-f" % args.profile, args, final_seed, args.final_pool_size,
            final_rej, False, elapsed, final_axis,
        )
    total = time.perf_counter() - started
    comparison = {
        "profile": args.profile,
        "seed": args.seed, "seed2": final_seed,
        "pool_sizes": {"main": args.pool_size, "final": args.final_pool_size},
        "equal_number_comparison": {
            "train_targeted": len(targeted), "train_random": len(random_train),
            "dev_targeted": len(targeted_dev), "dev_random": len(random_dev),
            "same_pool": True, "train_dev_pools_disjoint_from_final": True,
        },
        "final_independent_random_draw": True,
        "final_selection_used_hardness": False,
        "two_axis_diagnostics": {"main_pool": main_axis, "final_pool": final_axis,
                                 "axes": list(FEATURES) + ["practical_effect"]},
        "alternative_mark_diagnostic": {
            "recorded": True, "rerendered": False,
            "note": "Соседнее ребро записано; отдельный same-district benchmark НЕ создавался.",
        },
        "no_model_claims": NO_MODEL_CLAIMS,
        "methodology": METHODOLOGY,
        "generation_wall_seconds": round(total, 3),
        "splits": {
            key: {"dir": value["dir"], "rows": value["summary"]["rows"],
                  "groups": value["summary"]["districts"], "arms": value["arms"]}
            for key, value in report.items()
        },
        "rejections": {"main": main_rej, "final": final_rej},
    }
    with open(root / "selection_report.json", "w", encoding="utf-8", newline="\n") as handle:
        json.dump(comparison, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    root.mkdir(parents=True, exist_ok=True)
    if not args.quiet:
        print(json.dumps(comparison, ensure_ascii=False, indent=2))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.validate_only:
        return validate_only(args)
    try:
        return run(args)
    except (ValueError, OSError) as exc:
        sys.stderr.write("adaptive_stage.py: error: %s\n" % exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
