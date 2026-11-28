#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plan-agreement analysis of stored normalized predictions.

CPU-only, stdlib-only.  Reuses src/routing.py (greedy planner + truth evaluator)
and src/evaluate.py (prediction parsing/normalization + joint_exact field metric).
No inference, no retraining, no GPU, no source/data edits.

Writes, next to this file:
  summary.json   machine-readable aggregates and definitions
  per_row.jsonl  one auditable record per overall row (evaluated or rejected)
"""
from __future__ import annotations

import collections
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

import evaluate  # noqa: E402
import routing   # noqa: E402

DATASETS = {
    "gen3_synthetic_40": {
        "gold": "results/gen3/inputs/test_scored.jsonl",
        "adapters": {
            "gen2_random": "results/gen3/gen2_random_synthetic_structured.jsonl",
            "gen3_control": "results/gen3/gen3_control_synthetic_structured.jsonl",
            "gen3_contrast": "results/gen3/gen3_contrast_synthetic_structured.jsonl",
        },
    },
    "gen3_osm_24": {
        "gold": "results/gen3/inputs/osm_scored.jsonl",
        "adapters": {
            "gen1": "results/gen3/gen1_osm_structured.jsonl",
            "gen2_targeted": "results/gen3/gen2_targeted_osm_structured.jsonl",
            "gen2_random": "results/gen3/gen2_random_osm_structured.jsonl",
            "gen3_control": "results/gen3/gen3_control_osm_structured.jsonl",
            "gen3_contrast": "results/gen3/gen3_contrast_osm_structured.jsonl",
        },
    },
    "gen2_final_30": {
        "gold": "results/adaptive/inputs/final_scored.jsonl",
        "adapters": {
            "gen1": "results/adaptive/gen1_final_structured.jsonl",
            "gen2_targeted": "results/adaptive/gen2_targeted_final_structured.jsonl",
            "gen2_random": "results/adaptive/gen2_random_final_structured.jsonl",
        },
    },
}

CHANGED_VARIANTS = ("road", "road_shift", "deadline")
OUTCOME_KEYS = ("missed_windows", "unreached_orders", "unserved_orders", "on_time_orders")


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def plan_signature(plan):
    """Assignment + stop order: for each vehicle (sorted by id), its ordered order ids.

    Deliberately does NOT include road/path identities or travel times; those are
    reported separately as total_travel_minutes.
    """
    return tuple((r["vehicle_id"], tuple(r["orders"])) for r in sorted(plan["routes"], key=lambda r: r["vehicle_id"]))


def signature_text(sig):
    return " | ".join("%s:[%s]" % (v, ",".join(o)) for v, o in sig)


def on_time_count(ev):
    n = 0
    for r in ev["routes"]:
        for s in r.get("timeline", {}).get("stops", []):
            if s.get("kind") == "order" and s.get("within_window") is True:
                n += 1
    return n


def outcome(ev):
    return {
        "status": ev["status"],
        "missed_windows": len(ev["missed_windows"]),
        "unreached_orders": len(ev["unreached_orders"]),
        "unserved_orders": len(ev["unserved_orders"]),
        "orders_served": ev["orders_served"],
        "orders_total": ev["orders_total"],
        "on_time_orders": on_time_count(ev),
        "total_travel_minutes": sum(r.get("timeline", {}).get("total_travel_minutes", 0) or 0 for r in ev["routes"]),
    }


def validate_prediction(row, scenario):
    """Reject (do not evaluate, do not credit) malformed / unknown-id / impossible edits."""
    reasons = []
    if row.get("status") != "ok":
        reasons.append("invalid_status:" + str(row.get("status")))
    known_edges = set(e["id"] for e in scenario["edges"])
    known_orders = set(o["id"] for o in scenario["orders"])
    ce, pu = row.get("pred_closed_edges"), row.get("pred_deadline_updates")
    if not isinstance(ce, list):
        reasons.append("invalid_closed_edges_type")
    elif any((not isinstance(e, str)) or e not in known_edges for e in ce):
        reasons.append("unknown_edge_id")
    if not isinstance(pu, dict):
        reasons.append("invalid_deadline_updates_type")
    else:
        if any((not isinstance(k, str)) or k not in known_orders for k in pu):
            reasons.append("unknown_order_id")
        if any(isinstance(v, bool) or (not isinstance(v, int)) or v < 0 or v > 1440 for v in pu.values()):
            reasons.append("impossible_deadline_value")
    return reasons


def dataset_baseline(gold_rows):
    """Gold plan and no-edit plan, both evaluated under the same gold truth, ALL rows."""
    agg = {k: collections.Counter() for k in ("gold", "noedit")}
    for row in gold_rows.values():
        scenario = routing.normalize_scenario(row)
        gold = routing.normalize_edits(row["target"])
        gp = routing.plan_routes(scenario, gold)
        np_ = routing.plan_routes(scenario, routing.normalize_edits({}))
        ge = routing.evaluate_plan(gp, scenario, gold)
        ne = routing.evaluate_plan(np_, scenario, gold)
        for key, ev, plan in (("gold", ge, gp), ("noedit", ne, np_)):
            a = agg[key]
            o = outcome(ev)
            a["n"] += 1
            a["plan_feasible" if plan["status"] == "feasible" else "plan_infeasible"] += 1
            a["eval_feasible" if ev["status"] == "feasible" else "eval_infeasible"] += 1
            for k in OUTCOME_KEYS:
                a["sum_" + k] += o[k]
    return {k: dict(v) for k, v in agg.items()}


def evaluate_adapter(name, dname, cfg, gold_rows, per_row_out):
    struct = cfg["adapters"][name]
    rows = load_jsonl(ROOT / struct)
    raw_path = ROOT / struct.replace("_structured.jsonl", "_raw.jsonl")
    raws = ({str(r["id"]): r.get("prediction") for r in load_jsonl(raw_path)} if raw_path.exists() else {})
    counts = collections.Counter()
    reasons = collections.Counter()
    crosstab = collections.Counter()
    changed = collections.Counter()
    delta = collections.Counter()
    sums = collections.Counter()
    feats = collections.Counter()
    examples = {"notexact_same": [], "worst_on_time_drop": []}
    for row in rows:
        sid = str(row["id"])
        g = gold_rows.get(sid)
        if g is None:
            counts["N"] += 1
            counts["rejected"] += 1
            reasons["missing_gold_row"] += 1
            per_row_out.append({"dataset": dname, "adapter": name, "id": sid, "variant": row.get("variant"),
                                "evaluated": False, "rejection_reasons": ["missing_gold_row"]})
            continue
        scenario = routing.normalize_scenario(g)
        gold = routing.normalize_edits(g["target"])
        # Cross-check the real *_structured.jsonl schema against raw predictions using evaluate.py.
        if sid in raws:
            target, st = evaluate.parse_prediction(raws[sid], strict=False)
            if st == "ok" and (list(target.edges) != row.get("pred_closed_edges")
                               or dict(target.deadlines) != row.get("pred_deadline_updates")):
                counts["schema_mismatch"] += 1
        if (collections.Counter(row.get("gold_closed_edges") or []) != collections.Counter(gold["closed_edges"])
                or (row.get("gold_deadline_updates") or {}) != gold["deadline_updates"]):
            counts["gold_field_mismatch"] += 1
        counts["N"] += 1
        rs = validate_prediction(row, scenario)
        for r in rs:
            reasons[r] += 1
        if rs:
            counts["rejected"] += 1
            per_row_out.append({"dataset": dname, "adapter": name, "id": sid, "variant": row.get("variant"),
                                "evaluated": False, "rejection_reasons": rs, "gold_edits": gold,
                                "pred_fields": {"closed_edges": row.get("pred_closed_edges"),
                                                "deadline_updates": row.get("pred_deadline_updates")}})
            continue
        counts["valid"] += 1
        pred = routing.normalize_edits({"closed_edges": row["pred_closed_edges"],
                                        "deadline_updates": row["pred_deadline_updates"]})
        gp = routing.plan_routes(scenario, gold)
        pp = routing.plan_routes(scenario, pred)
        ep = routing.plan_routes(scenario, routing.normalize_edits({}))
        ge = routing.evaluate_plan(gp, scenario, gold)
        pe = routing.evaluate_plan(pp, scenario, gold)
        ee = routing.evaluate_plan(ep, scenario, gold)
        gt, _ = evaluate.normalize_target(gold, strict=False)
        pt, _ = evaluate.normalize_target(pred, strict=False)
        exact = bool(gt and pt) and bool(evaluate.score_one(gt, pt, True)["joint_exact"])
        same = plan_signature(gp) == plan_signature(pp)
        crosstab[("exact" if exact else "notexact") + "_" + ("same" if same else "diff")] += 1
        counts["exact_fields" if exact else "not_exact_fields"] += 1
        counts["same_plan" if same else "diff_plan"] += 1
        if row.get("variant") in CHANGED_VARIANTS:
            changed["N"] += 1
            changed["exact_fields" if exact else "not_exact_fields"] += 1
            changed["same_plan" if same else "diff_plan"] += 1
        go, po, eo = outcome(ge), outcome(pe), outcome(ee)
        for k in OUTCOME_KEYS:
            delta["d_" + k] += po[k] - go[k]
            sums["gold_" + k] += go[k]
            sums["pred_" + k] += po[k]
            sums["noedit_" + k] += eo[k]
        d_ot = po["on_time_orders"] - go["on_time_orders"]
        delta["d_on_time_vs_noedit"] += po["on_time_orders"] - eo["on_time_orders"]
        feats["ontime_worse" if d_ot < 0 else ("ontime_better" if d_ot > 0 else "ontime_same")] += 1
        for k, ok in (("gold", go["status"] == "feasible"), ("pred", po["status"] == "feasible"),
                      ("noedit", eo["status"] == "feasible")):
            feats[k + "_feasible" if ok else k + "_infeasible"] += 1
        gs, ps = plan_signature(gp), plan_signature(pp)
        per_row_out.append({
            "dataset": dname, "adapter": name, "id": sid, "variant": row.get("variant"), "evaluated": True,
            "gold_edits": gold, "pred_edits": pred, "exact_fields": exact, "same_plan": same,
            "gold_plan_signature": [list(x) for x in gs],
            "pred_plan_signature": [list(x) for x in ps],
            "gold_plan_signature_text": signature_text(gs),
            "pred_plan_signature_text": signature_text(ps),
            "gold_outcome": go, "pred_outcome": po, "noedit_outcome": eo,
            "delta_pred_minus_gold": {k: po[k] - go[k] for k in OUTCOME_KEYS},
        })
        if not exact and same and len(examples["notexact_same"]) < 5:
            examples["notexact_same"].append({
                "id": sid, "variant": row.get("variant"), "gold_edits": gold, "pred_edits": pred,
                "plan_signature_text": signature_text(gs), "on_time_orders": go["on_time_orders"],
                "missed_windows": go["missed_windows"],
            })
        examples["worst_on_time_drop"].append((d_ot, sid, row.get("variant"), gold, pred, go, po))
    examples["worst_on_time_drop"] = sorted(examples["worst_on_time_drop"], key=lambda x: (x[0], x[1]))[:5]
    examples["worst_on_time_drop"] = [
        {"delta_on_time": x[0], "id": x[1], "variant": x[2], "gold_edits": x[3],
         "pred_edits": x[4], "gold_outcome": x[5], "pred_outcome": x[6]}
        for x in examples["worst_on_time_drop"]
    ]
    return {
        "adapter": name, "dataset": dname, "structured_file": struct,
        "N_overall": counts["N"], "valid_denominator": counts["valid"], "rejected": counts["rejected"],
        "rejection_reasons": dict(reasons),
        "exact_fields": counts["exact_fields"], "same_plan": counts["same_plan"],
        "exact_vs_plan_crosstab": dict(crosstab),
        "changed_rows": dict(changed),
        "outcome_sums": dict(sums),
        "deltas_pred_minus_gold": dict(delta),
        "on_time_delta_distribution": {k: feats[k] for k in ("ontime_worse", "ontime_same", "ontime_better")},
        "feasibility_rows": {k: feats[k] for k in ("gold_feasible", "gold_infeasible", "pred_feasible",
                                                   "pred_infeasible", "noedit_feasible", "noedit_infeasible")},
        "schema_check": {"raw_predictions_found": len(raws),
                         "structured_vs_raw_mismatches": counts["schema_mismatch"],
                         "structured_vs_scenario_gold_mismatches": counts["gold_field_mismatch"]},
        "examples": examples,
    }


def main():
    started = time.time()
    per_row = []
    summary = {"meta": {
        "purpose": "Top-priority route agreement from saved normalized predictions; no inference/retraining/GPU.",
        "reused_code": ["src/routing.py (plan_routes, evaluate_plan)", "src/evaluate.py (parse_prediction, normalize_target, score_one)"],
        "truth": "Inline gold 'target' edits of each row; evaluate_plan recomputes every leg on the truth graph for the FIXED stop order of the candidate plan and rechecks truth deadlines.",
        "not_claimed": "No comparison of literal road/path identities; this is NOT an exact route-road match claim. Travel length/time are separate metrics (total_travel_minutes).",
        "plan_signature": "tuple over vehicles sorted by id of (vehicle_id, ordered tuple of order ids) = assignment + stop order.",
        "exact_fields": "evaluate.py joint_exact: Counter(closed_edges) equality AND deadline_updates dict equality.",
        "on_time_orders": "count of order stops with within_window == True in the truth evaluation timeline.",
        "deltas": "pred minus gold, both plans simulated under the same gold truth; no-edit comparator also under gold truth.",
        "rejection_rule": "status != ok, unknown edge id, unknown order id, or impossible deadline value (non-int/bool/<0/>1440) => rejected/non-evaluated, never substituted by empty edits and never credited.",
        "denominators": "N_overall counts all rows; valid_denominator excludes rejected rows; both reported.",
        "changed_variants": list(CHANGED_VARIANTS),
        "heuristic": routing.HEURISTIC_NOTE,
    }}
    summary["baselines"] = {}
    summary["datasets"] = {}
    for dname, cfg in DATASETS.items():
        gold_rows = {str(r["id"]): r for r in load_jsonl(ROOT / cfg["gold"])}
        summary["baselines"][dname] = dataset_baseline(gold_rows)
        summary["datasets"][dname] = {}
        for name in cfg["adapters"]:
            summary["datasets"][dname][name] = evaluate_adapter(name, dname, cfg, gold_rows, per_row)
    focus = [summary["datasets"][d]["gen2_random"] for d in ("gen3_synthetic_40", "gen3_osm_24", "gen2_final_30")
             if "gen2_random" in summary["datasets"][d]]
    summary["gen2_random_focus"] = focus
    summary["runtime_seconds"] = round(time.time() - started, 2)
    (HERE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (HERE / "per_row.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in per_row) + "\n", encoding="utf-8")
    print("wrote summary.json and per_row.jsonl (%d rows, %.2fs)" % (len(per_row), summary["runtime_seconds"]))
    for d in summary["datasets"]:
        for name, b in summary["datasets"][d].items():
            print("%-17s %-13s N=%d valid=%d rejected=%d exact=%d same_plan=%d d_ontime=%+d" % (
                d, name, b["N_overall"], b["valid_denominator"], b["rejected"], b["exact_fields"],
                b["same_plan"], b["deltas_pred_minus_gold"].get("d_on_time_orders", 0)))


if __name__ == "__main__":
    main()
