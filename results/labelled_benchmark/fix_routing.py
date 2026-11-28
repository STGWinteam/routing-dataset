#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Post-run analysis fix: scope routing to holdout test rows and add compact closure-ID summary."""
from __future__ import annotations
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(".")
PY = "python3"
ROUTING = ROOT / "src" / "routing.py"
OUT = ROOT / "results" / "labelled_benchmark"
REPORT = OUT / "reproducibility.md"
ENV = os.environ.copy()
ENV["HF_HUB_OFFLINE"] = "1"
ENV["TRANSFORMERS_OFFLINE"] = "1"

GOLDS = {"synthetic": ROOT / "data" / "labelled_demo" / "dataset.jsonl",
         "osm": ROOT / "data" / "osm_labelled_demo" / "dataset.jsonl"}
PHASES = [("baseline_synthetic", "synthetic"), ("baseline_osm", "osm"),
          ("after_synthetic", "synthetic"), ("after_osm", "osm")]


def rj(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def wj(p, o):
    Path(p).write_text(json.dumps(o, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def wjl(p, rows):
    Path(p).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def agg(e):
    return {"status": e.get("status"), "orders_total": e.get("orders_total"),
            "orders_served": e.get("orders_served"),
            "disconnected_legs": len(e.get("disconnected_legs", [])),
            "missed_windows": len(e.get("missed_windows", [])),
            "unreached_orders": len(e.get("unreached_orders", [])),
            "unserved_orders": len(e.get("unserved_orders", []))}


def total(items):
    return {"n_rows": len(items), "feasible": sum(1 for x in items if x["status"] == "feasible"),
            "orders_total": sum(x["orders_total"] or 0 for x in items),
            "orders_served": sum(x["orders_served"] or 0 for x in items),
            "disconnected_legs": sum(x["disconnected_legs"] for x in items),
            "missed_windows": sum(x["missed_windows"] for x in items),
            "unreached_orders": sum(x["unreached_orders"] for x in items),
            "unserved_orders": sum(x["unserved_orders"] for x in items)}


def main():
    scenario_paths = {}
    for name, gold in GOLDS.items():
        rows = [r for r in rj(gold) if r.get("split") == "test"]
        sp = OUT / (name + "_test_scenarios.jsonl")
        wjl(sp, rows)
        scenario_paths[name] = sp
        print("scenarios", name, len(rows))
    for phase, name in PHASES:
        ap = OUT / (phase + "_routing_aggregate.json")
        old = json.loads(ap.read_text(encoding="utf-8"))
        cmd = [PY, str(ROUTING), str(scenario_paths[name]),
               "--predictions", str(OUT / (phase + "_valid_preds.jsonl")),
               "--json", "--out", str(OUT / (phase + "_routing.json"))]
        proc = subprocess.run(cmd, cwd=str(ROOT), env=ENV, capture_output=True, text=True)
        if proc.returncode != 0:
            print("ROUTING FAILED", phase, proc.stderr[-500:])
            continue
        payload = json.loads((OUT / (phase + "_routing.json")).read_text(encoding="utf-8"))
        bs, ms, per = [], [], []
        vm = {str(r["id"]): r["variant"] for r in rj(GOLDS[name])}
        for rep in payload.get("reports", []):
            b = agg(rep["baseline_under_truth"])
            bs.append(b)
            for p in rep.get("predictions", []):
                m = agg(p["evaluation_under_truth"])
                ms.append(m)
                per.append({"id": rep["scenario_id"],
                            "variant": vm.get(str(rep["scenario_id"]), "?"),
                            "model_edits": p["prediction"],
                            "baseline_under_true_graph": b,
                            "valid_model_edits_under_true_graph": m,
                            "prediction_error": p.get("prediction_error")})
        keep = ("phase", "routing_script", "heuristic", "model_edits_source",
                "valid_predictions_used", "invalid_predictions_excluded", "invalid_ids")
        res = {k: old[k] for k in keep if k in old}
        res.update({"scenario_scope": "split=test only (%d rows)" % len(rj(scenario_paths[name])),
                    "unmatched_prediction_ids": payload.get("unmatched_prediction_ids", []),
                    "baseline_no_edits_under_true_graph": total(bs),
                    "valid_model_edits_under_true_graph": total(ms),
                    "per_row": per,
                    "note": ("baseline = plan on the unmodified true graph under ground truth; "
                             "model = plan under VALID predicted edits under the same ground truth. "
                             "Scenario rows restricted to the holdout test split; invalid outputs "
                             "excluded, never substituted as no-edit answers.")})
        wj(ap, res)
        print("ROUTING", phase, "baseline", res["baseline_no_edits_under_true_graph"],
              "model", res["valid_model_edits_under_true_graph"])
    closure = {}
    for phase, _ in PHASES + [("train_diagnostic", "synthetic")]:
        rows = [r for r in rj(OUT / (phase + "_structured.jsonl")) if r.get("is_closure_positive")]
        closure[phase] = [{"id": r["id"], "variant": r["variant"],
                           "gold_closed_edges": r["gold_closed_edges"],
                           "pred_closed_edges": r["pred_closed_edges"],
                           "closure_multiset_exact": r["closure_multiset_exact"],
                           "status": r["status"]} for r in rows]
    wj(OUT / "closure_ids_positives.json", closure)
    sp = OUT / "summary_counts.json"
    if sp.exists():
        summary = json.loads(sp.read_text(encoding="utf-8"))
        for phase, _ in PHASES:
            if phase in summary.get("phases", {}):
                d = json.loads((OUT / (phase + "_routing_aggregate.json")).read_text(encoding="utf-8"))
                summary["phases"][phase]["routing"] = {k: v for k, v in d.items() if k != "per_row"}
        summary["closure_ids_positives_file"] = "closure_ids_positives.json"
        wj(sp, summary)
    text = REPORT.read_text(encoding="utf-8")
    s = text.index("## Routing on the true graph vs VALID model edits")
    e = text.index("## Artifacts")
    lines = ["## Routing on the true graph vs VALID model edits", ""]
    lines.append("- Scenario scope corrected to holdout test rows only: synthetic=18, OSM=12 (the previous aggregate used all split rows in the baseline denominator).")
    for phase, _ in PHASES:
        d = json.loads((OUT / (phase + "_routing_aggregate.json")).read_text(encoding="utf-8"))
        b = d["baseline_no_edits_under_true_graph"]
        m = d["valid_model_edits_under_true_graph"]
        lines.append("- %s: valid_edits=%d, invalid_excluded=%d; baseline feasible=%d/%d served=%d/%d | model feasible=%d/%d served=%d/%d missed=%d unserved=%d" %
                     (phase, d["valid_predictions_used"], d["invalid_predictions_excluded"],
                      b["feasible"], b["n_rows"], b["orders_served"], b["orders_total"],
                      m["feasible"], m["n_rows"], m["orders_served"], m["orders_total"],
                      m["missed_windows"], m["unserved_orders"]))
    lines.append("- Invalid outputs were never substituted as no-edit answers. Compact per-row: <phase>_routing_aggregate.json; raw: <phase>_routing.json.")
    lines.append("")
    lines.append("## Closure IDs on positives (compact)")
    for phase, items in closure.items():
        lines.append("- %s: %s" % (phase, json.dumps(
            [{"id": x["id"], "gold": x["gold_closed_edges"], "pred": x["pred_closed_edges"],
              "exact": x["closure_multiset_exact"], "status": x["status"]} for x in items],
            ensure_ascii=False)))
    lines.append("- Full per-row detail: <phase>_structured.jsonl; compact file: closure_ids_positives.json.")
    lines.append("")
    REPORT.write_text(text[:s] + "\n".join(lines) + text[e:], encoding="utf-8")
    print("DONE")


if __name__ == "__main__":
    main()
