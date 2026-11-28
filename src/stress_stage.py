#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Separate reproducible stress stage for the CDEK project.

SCOPE: this file plus, when executed, the optional directory data/stress_demo.
It does NOT touch the original 36-scenario demo, the docs, or any other source.
All generation/rendering/validation is imported from src/generate.py; all
planning/evaluation is imported from src/routing.py. No code is copied.

WHY THIS EXISTS
The shipped demo (seed 7, district-01..12, 36 rows) has wide delivery windows:
0/36 rows produce any missed window under ground-truth edits. This module
constructs a deliberately FILTERED stress subset where the effect is real.

METHOD / SELECTION BIAS (explicit, NOT a representative sample)
For each fresh district we first tighten every order window to
[earliest, earliest + s] with s drawn deterministically from 60..180 min,
then search for a known single-modality edit such that:
  (1) the original plan built on the UNMODIFIED (base) scenario is feasible;
  (2) evaluating that SAME original plan under the ACTUAL edited conditions
      misses >=1 order (deadline: >=1 missed time window; road: >=1 missed
      window or disconnected/unreached/unserved order);
  (3) a gold-constraint replan under the same edits serves ALL orders with no
      missed window, disconnected leg, unreachable or unserved order.
Only districts satisfying the rule are kept, and only up to requested quotas.
This is a biased, purpose-built stress set: it is selected BECAUSE the effect
is present. Rates on it are NOT estimates for the general generator/demo.

FRESH SEEDS / NO TRAINING OVERLAP
Defaults: seed 20261128, district indices 60+ (district-61...), split "test".
Original demo: seed 7, district-01..12. No seed or district id is reused.
Selection is deterministic and reproducible from CLI arguments.

MODALITY CONTRACT
As in generate.py: within a pair the base scenario is identical across all
three variants; road differs only in PNG (closed edge, text unchanged);
deadline differs only in instruction text (PNG bytes identical). Edits are
recomputed after window tightening so target/instruction stay consistent;
images are re-rendered via generate.render_map when a different closed edge
is selected.

NO MODEL CLAIMS
No Qwen / VLM / model inference is performed or claimed. Plans come from the
transparent greedy heuristic in routing.py and are feasible constructions,
NOT proven optima.

Usage:
  python3 src/stress_stage.py --out data/stress_demo
  python3 src/stress_stage.py --out data/stress_demo --validate-only
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

import generate  # noqa: E402  (reuse graph/edges/render/instruction/contract)
import routing   # noqa: E402  (reuse planner + ground-truth evaluator)

TRAIN_SEED = 7
TRAIN_DISTRICTS = 12
DEFAULT_SEED = 20261128
DEFAULT_DISTRICT_START = 60
DEFAULT_TIGHT_SLACK_MIN = 60
DEFAULT_TIGHT_SLACK_MAX = 180
DEADLINE_DELTAS = (20, 30, 40, 50, 60)
VARIANTS = generate.VARIANTS

METHODOLOGY = (
    "Filtered stress construction, not a benchmark sample. Tighten each order "
    "window to [earliest, earliest+s], s deterministic in 60..180 min; keep "
    "only pairs where the base plan is feasible, the SAME plan under the real "
    "edit misses >=1 order, and a gold-constraint replan serves every order "
    "with no missed window/disconnected leg/unreached/unserved order."
)
SELECTION_BIAS = (
    "This subset is deliberately selected because the lateness effect is "
    "present; it is not randomly drawn and is not representative. The source "
    "36-row demo has 0/36 scenarios with any missed window, so no rate from "
    "this stress subset may be generalized to it or to the generator."
)
NO_MODEL_CLAIMS = (
    "No model inference was performed. No claim about Qwen or any VLM is made. "
    "All plans are feasible constructions of a deterministic greedy heuristic, "
    "not proven optima."
)


def make_gen_args() -> argparse.Namespace:
    return argparse.Namespace(orders_min=20, orders_max=30, couriers_min=2, couriers_max=4)


def edits(raw: Optional[dict]) -> dict:
    return routing.normalize_edits(raw or {})


def plan(row: dict, e: dict) -> dict:
    return routing.plan_routes(routing.normalize_scenario(row), e)


def evaluate(plan_obj: dict, row: dict, e: dict) -> dict:
    return routing.evaluate_plan(plan_obj, routing.normalize_scenario(row), e)


def has_miss(ev: dict) -> bool:
    return bool(ev["missed_windows"] or ev["disconnected_legs"]
                or ev["unreached_orders"] or ev["unserved_orders"])


def gold_feasible(ev: dict) -> bool:
    return ev["status"] == "feasible" and not has_miss(ev) and not ev["coverage_issue"]


def travel_minutes(ev: dict) -> int:
    return sum(r["timeline"]["total_travel_minutes"]
               for r in ev["routes"] if "timeline" in r)


def ev_stats(ev: dict) -> Dict[str, Any]:
    return {
        "status": ev["status"],
        "orders_served": ev["orders_served"],
        "orders_total": ev["orders_total"],
        "missed_windows_count": len(ev["missed_windows"]),
        "missed_order_ids": [m["order_id"] for m in ev["missed_windows"]],
        "missed_details": [
            {"order_id": m["order_id"], "arrival": m["arrival"],
             "service_start": m["service_start"], "deadline": m["deadline"]}
            for m in ev["missed_windows"]
        ],
        "disconnected_legs": len(ev["disconnected_legs"]),
        "unreached_orders": list(ev["unreached_orders"]),
        "unserved_orders": [u["id"] for u in ev["unserved_orders"]],
        "coverage_issue": ev["coverage_issue"],
        "total_travel_minutes": travel_minutes(ev),
    }


def apply_deadline_edit(rows: List[dict], order_id: str, changed: int) -> None:
    drow = next(r for r in rows if r["variant"] == "deadline")
    drow["target"] = {"closed_edges": [], "deadline_updates": {order_id: changed}}
    drow["instruction"] = generate.instruction_text((order_id, changed))


def build_candidate(seed: int, idx: int, gen_args: argparse.Namespace,
                    tmp_rel: Path, tmp_abs: Path,
                    slack_min: int, slack_max: int):
    rows, meta = generate.build_district_rows(
        seed, idx, 1000, gen_args, tmp_rel, tmp_abs
    )
    rng = random.Random(seed * 1000033 + idx * 104729 + 60)
    tight = [
        dict(o, deadline=o["earliest"] + rng.randint(slack_min, slack_max))
        for o in rows[0]["scenario"]["orders"]
    ]
    for row in rows:
        row["scenario"]["orders"] = copy.deepcopy(tight)
        row["split"] = "test"
    for o in tight:
        if o["deadline"] - o["earliest"] >= 45:
            apply_deadline_edit(rows, o["id"], o["deadline"] - 20)
            break
    base_plan = plan(rows[0], edits(None))
    return rows, meta, tight, base_plan


def select_deadline(rows: List[dict], base_plan: dict,
                    orders: List[dict]) -> Optional[dict]:
    base = rows[0]
    for o in orders:
        slack = o["deadline"] - o["earliest"]
        for delta in DEADLINE_DELTAS:
            if delta >= slack - 10:
                continue
            changed = o["deadline"] - delta
            if changed < o["earliest"] + 5:
                continue
            e = edits({"deadline_updates": {o["id"]: changed}})
            oe = evaluate(base_plan, base, e)
            if not oe["missed_windows"]:
                continue
            gp = plan(base, e)
            ge = evaluate(gp, base, e)
            if not gold_feasible(ge):
                continue
            return {
                "edit": {
                    "kind": "deadline",
                    "order_id": o["id"],
                    "old_deadline": o["deadline"],
                    "new_deadline": changed,
                    "shortening_minutes": delta,
                    "window_slack_minutes": slack,
                },
                "original_plan_under_truth": ev_stats(oe),
                "gold_replan_under_truth": ev_stats(ge),
            }
    return None


def select_road(rows: List[dict], base_plan: dict) -> Optional[dict]:
    base = rows[0]
    for edge in base["scenario"]["edges"]:
        e = edits({"closed_edges": [edge["id"]]})
        oe = evaluate(base_plan, base, e)
        if not has_miss(oe):
            continue
        gp = plan(base, e)
        ge = evaluate(gp, base, e)
        if not gold_feasible(ge):
            continue
        return {
            "edit": {
                "kind": "road",
                "closed_edge": edge["id"],
                "edge_minutes": edge["minutes"],
                "u": edge["u"],
                "v": edge["v"],
            },
            "original_plan_under_truth": ev_stats(oe),
            "gold_replan_under_truth": ev_stats(ge),
        }
    return None


def rerender_road(rows: List[dict], seed: int, idx: int,
                  closed_edge: str, out_dir: Path) -> None:
    base = rows[0]
    rng = random.Random(seed * 100003 + idx * 7919 + 17)
    cols = rng.randint(4, 5)
    nrows = rng.randint(4, 5)
    nodes, _ = generate.build_graph(rng, cols, nrows)
    road = next(r for r in rows if r["variant"] == "road")
    dest = out_dir / road["image"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    generate.render_map(
        dest, base["district_id"], nodes,
        base["scenario"]["edges"], base["scenario"]["orders"],
        base["scenario"]["vehicles"], closed_edge,
    )


def pair_record(rows: List[dict], seed: int, idx: int, kind: str,
                sel: dict, base_plan: dict) -> dict:
    base = rows[0]
    rec = {
        "pair_id": base["pair_id"],
        "district_id": base["district_id"],
        "district_index": idx,
        "seed": seed,
        "kind": kind,
        "split": "test",
        "base_plan_status": base_plan["status"],
        "base_plan_travel_minutes": sum(
            r["timeline"]["total_travel_minutes"] for r in base_plan["routes"]
        ),
    }
    rec.update(sel)
    return rec


def modality_checks(rows: List[dict], out_dir: Path) -> Dict[str, Any]:
    groups: Dict[str, Dict[str, dict]] = defaultdict(dict)
    for row in rows:
        groups[row["pair_id"]][row["variant"]] = row
    problems: Dict[str, List[str]] = {
        "wrong_variant_set": [], "scenario_mismatch": [],
        "instruction_mismatch": [], "deadline_image_mismatch": [],
        "road_image_identical_to_base": [], "instruction_target_mismatch": [],
    }
    for pid, variants in groups.items():
        if set(variants) != set(VARIANTS):
            problems["wrong_variant_set"].append(pid)
            continue
        b, ro, de = variants["base"], variants["road"], variants["deadline"]
        if b["scenario"] != ro["scenario"] or b["scenario"] != de["scenario"]:
            problems["scenario_mismatch"].append(pid)
        if b["instruction"] != ro["instruction"]:
            problems["instruction_mismatch"].append(pid)
        rb = (out_dir / b["image"]).read_bytes()
        rro = (out_dir / ro["image"]).read_bytes()
        rde = (out_dir / de["image"]).read_bytes()
        if rb != rde:
            problems["deadline_image_mismatch"].append(pid)
        if rb == rro:
            problems["road_image_identical_to_base"].append(pid)
        updates = de["target"]["deadline_updates"]
        if updates:
            oid, val = next(iter(updates.items()))
            if f"{oid} изменён" not in de["instruction"] or f"{val} минут" not in de["instruction"]:
                problems["instruction_target_mismatch"].append(pid)
    return {
        "pairs_checked": len(groups),
        "problems": problems,
        "all_ok": all(not v for v in problems.values()),
    }


def read_jsonl(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def run(args: argparse.Namespace) -> int:
    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rel_images = Path(args.images_dir)
    gen_args = make_gen_args()
    counts = {
        "districts_examined": 0, "skipped_base_infeasible": 0,
        "deadline_candidates_found": 0, "road_candidates_found": 0,
        "districts_written": 0, "stop_reason": "quota_or_scan_limit",
    }
    pairs: List[dict] = []
    written_rows: List[dict] = []
    all_district_ids: List[str] = []

    with tempfile.TemporaryDirectory(prefix="cdek_stress_") as td:
        tmp_root = Path(td)
        tmp_abs = tmp_root / rel_images
        tmp_abs.mkdir(parents=True, exist_ok=True)
        upper = args.district_start + args.tries
        for idx in range(args.district_start, upper):
            counts["districts_examined"] += 1
            rows, _meta, tight, base_plan = build_candidate(
                args.seed, idx, gen_args, rel_images, tmp_abs,
                args.tight_slack_min, args.tight_slack_max,
            )
            if base_plan["status"] != "feasible":
                counts["skipped_base_infeasible"] += 1
                continue
            dsel = None
            rsel = None
            if counts["deadline_candidates_found"] < args.deadline_pairs:
                dsel = select_deadline(rows, base_plan, tight)
                if dsel:
                    counts["deadline_candidates_found"] += 1
            if counts["road_candidates_found"] < args.road_pairs:
                rsel = select_road(rows, base_plan)
                if rsel:
                    counts["road_candidates_found"] += 1
            if dsel is None and rsel is None:
                continue
            if dsel:
                apply_deadline_edit(rows, dsel["edit"]["order_id"], dsel["edit"]["new_deadline"])
            if rsel:
                road = next(r for r in rows if r["variant"] == "road")
                road["target"] = {
                    "closed_edges": [rsel["edit"]["closed_edge"]],
                    "deadline_updates": {},
                }
            for row in rows:
                src = tmp_root / row["image"]
                dst = out_dir / row["image"]
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(str(src), str(dst))
            if rsel:
                rerender_road(rows, args.seed, idx, rsel["edit"]["closed_edge"], out_dir)
            if dsel:
                pairs.append(pair_record(rows, args.seed, idx, "deadline", dsel, base_plan))
            if rsel:
                pairs.append(pair_record(rows, args.seed, idx, "road", rsel, base_plan))
            written_rows.extend(rows)
            all_district_ids.append(rows[0]["district_id"])
            counts["districts_written"] += 1
            if (counts["deadline_candidates_found"] >= args.deadline_pairs
                    and counts["road_candidates_found"] >= args.road_pairs):
                counts["stop_reason"] = "quotas_met"
                break

    jsonl_path = out_dir / args.jsonl_name
    with jsonl_path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in written_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    checks = modality_checks(written_rows, out_dir)
    summary = generate.validate_dataset(written_rows, out_dir)
    report = {
        "generated_by": "src/stress_stage.py",
        "seed": args.seed,
        "district_start": args.district_start,
        "district_scan_limit": args.tries,
        "tight_slack_minutes": [args.tight_slack_min, args.tight_slack_max],
        "deadline_pair_target": args.deadline_pairs,
        "road_pair_target": args.road_pairs,
        "fresh_vs_original": {
            "original_demo": {"seed": TRAIN_SEED, "districts": TRAIN_DISTRICTS,
                              "id_range": "district-01..district-12"},
            "stress": {"seed": args.seed, "district_ids": all_district_ids, "split": "test"},
            "overlap": "none (distinct seed and distinct district ids)",
        },
        "methodology": METHODOLOGY,
        "selection_bias": SELECTION_BIAS,
        "model_claims": NO_MODEL_CLAIMS,
        "planner": routing.HEURISTIC_NOTE,
        "counts": counts,
        "pairs": pairs,
        "modality_checks": checks,
        "dataset_validation": summary,
    }
    report_path = out_dir / args.report_name
    with report_path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.write("\n")
    print(json.dumps({
        "out": str(out_dir), "jsonl": str(jsonl_path), "report": str(report_path),
        "counts": counts, "pairs": len(pairs),
        "modality_checks_all_ok": checks["all_ok"],
        "rows": summary["rows"],
    }, ensure_ascii=False, indent=2))
    return 0


def validate_only(args: argparse.Namespace) -> int:
    out_dir = Path(args.out).expanduser().resolve()
    rows = read_jsonl(out_dir / args.jsonl_name)
    summary = generate.validate_dataset(rows, out_dir)
    checks = modality_checks(rows, out_dir)
    print(json.dumps({"out": str(out_dir), "dataset_validation": summary,
                      "modality_checks": checks}, ensure_ascii=False, indent=2))
    return 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Isolated stress stage: filtered pairs with real lateness and feasible gold replan."
    )
    parser.add_argument("--out", default="data/stress_demo")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--district-start", type=int, default=DEFAULT_DISTRICT_START)
    parser.add_argument("--tries", type=int, default=120)
    parser.add_argument("--deadline-pairs", type=int, default=3)
    parser.add_argument("--road-pairs", type=int, default=2)
    parser.add_argument("--tight-slack-min", type=int, default=DEFAULT_TIGHT_SLACK_MIN)
    parser.add_argument("--tight-slack-max", type=int, default=DEFAULT_TIGHT_SLACK_MAX)
    parser.add_argument("--jsonl-name", default="stress.jsonl")
    parser.add_argument("--report-name", default="stress_report.json")
    parser.add_argument("--images-dir", default="images")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)
    if args.tries < 1 or args.deadline_pairs < 0 or args.road_pairs < 0:
        parser.error("tries must be >=1 and pair targets >=0")
    if args.deadline_pairs + args.road_pairs == 0:
        parser.error("at least one pair target must be positive")
    if not (20 <= args.tight_slack_min <= args.tight_slack_max <= 600):
        parser.error("tight slack must satisfy 20 <= min <= max <= 600")
    if args.district_start <= TRAIN_DISTRICTS:
        parser.error("district-start must exceed the original demo district count (%d)" % TRAIN_DISTRICTS)
    if Path(args.jsonl_name).name != args.jsonl_name or Path(args.report_name).name != args.report_name:
        parser.error("file names must not contain paths")
    rel = Path(args.images_dir)
    if rel.is_absolute() or ".." in rel.parts:
        parser.error("--images-dir must be a relative subdirectory")
    return args


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.validate_only:
        return validate_only(args)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
