#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Frozen base reference: inference only, no adapter, on exact Gen3 inputs."""
from __future__ import annotations
import collections
import importlib.util
import json
import os
import shlex
import subprocess
import time
from pathlib import Path

ROOT = Path(".")
PY = "python3"
EVAL = ROOT / "src" / "evaluate.py"
RUNV2 = ROOT / "results" / "labelled_benchmark" / "run_v2.py"
OUT = ROOT / "results" / "frozen_reference"
MODEL = "mlx-community/Qwen3-VL-2B-Instruct-4bit"

DATASETS = {
    "synthetic": {
        "gold": ROOT / "results" / "gen3" / "inputs" / "test_scored.jsonl",
        "prior_raw": ROOT / "results" / "gen3" / "gen2_random_synthetic_raw.jsonl",
    },
    "osm": {
        "gold": ROOT / "results" / "gen3" / "inputs" / "osm_scored.jsonl",
        "prior_raw": ROOT / "results" / "gen3" / "gen2_random_osm_raw.jsonl",
    },
}
MAX_TOKENS = 256
TEMPERATURE = 0.0
ENV = os.environ.copy()
ENV["HF_HUB_OFFLINE"] = "1"
ENV["TRANSFORMERS_OFFLINE"] = "1"
_log = []


def log(msg):
    line = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " " + str(msg)
    _log.append(line)
    print(line, flush=True)


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    Path(path).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def run(cmd, label):
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(ROOT), env=ENV, capture_output=True, text=True)
    dt = time.time() - t0
    log("%s: exit=%d wall=%.3fs cmd=%s" % (label, proc.returncode, dt, shlex.join(str(c) for c in cmd)))
    if proc.stderr.strip():
        log("%s stderr (last 600): %s" % (label, proc.stderr.strip()[-600:]))
    return proc, dt


def ev_module():
    spec = importlib.util.spec_from_file_location("eval_frozen", str(EVAL))
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    return ev


def metrics(phase, gold, ev):
    rows = read_jsonl(gold)
    preds = {str(p["id"]): p.get("prediction") for p in read_jsonl(OUT / (phase + "_raw.jsonl"))}
    by_pair = collections.defaultdict(dict)
    per = []
    status = collections.Counter()
    for row in rows:
        raw = preds.get(str(row["id"]))
        target, st = ev.parse_prediction(raw, strict=False)
        status[st] += 1
        gt, _ = ev.normalize_target(row.get("target"), strict=False)
        valid = st == "ok"
        edges = bool(target) and collections.Counter(target.edges) == collections.Counter(gt.edges)
        dead = bool(target) and target.deadlines == gt.deadlines
        joint = edges and dead
        by_pair[str(row["pair_id"])][str(row["variant"])] = {"valid": valid, "edges": edges, "deadline": dead, "joint": joint}
        per.append({"id": row["id"], "pair_id": row["pair_id"], "variant": row["variant"],
                    "status": st, "valid": valid, "joint": joint, "edges": edges, "deadline": dead,
                    "gold_closed_edges": list(gt.edges) if gt else [],
                    "pred_closed_edges": list(target.edges) if target else [],
                    "gold_deadline_updates": dict(gt.deadlines) if gt else {},
                    "pred_deadline_updates": dict(target.deadlines) if target else {},
                    "deadline_pred_empty": bool(target) and dict(target.deadlines) == {},
                    "raw_preview": (raw[:400] if isinstance(raw, str) else raw)})
    write_jsonl(OUT / (phase + "_structured.jsonl"), per)
    rep = json.loads((OUT / (phase + "_score.json")).read_text(encoding="utf-8"))
    p = rep["paired"]
    dp = [x for x in per if x["variant"] == "deadline" and x["gold_deadline_updates"]]
    dn = [x for x in per if x["variant"] in ("base", "road", "road_shift") and not x["gold_deadline_updates"]]
    both = [d for d in by_pair.values() if "road" in d and "road_shift" in d]
    return {"n_rows": len(rows), "status_breakdown": dict(status),
            "valid": rep["overall"]["valid"], "joint_exact": rep["overall"]["joint_exact"],
            "edges_multiset": rep["overall"]["edges_multiset"], "deadlines_exact": rep["overall"]["deadlines_exact"],
            "by_variant_joint": {k: v["joint_exact"] for k, v in rep["by_variant"].items()},
            "road_exact": sum(1 for x in per if x["variant"] == "road" and x["joint"]),
            "pair_success_base_road": p["pair_success_base_road"],
            "pair_success_base_deadline": p["pair_success_base_deadline"],
            "triplet_all_correct": p["triplet_all_correct"],
            "both_positive_roads_exact": {"correct": sum(1 for d in both if d["road"]["joint"] and d["road_shift"]["joint"]), "total": len(both)},
            "deadline_positive_retention": {"correct": sum(1 for x in dp if x["deadline"]), "total": len(dp)},
            "deadline_negative_retention": {"correct": sum(1 for x in dn if x["deadline_pred_empty"]), "total": len(dn)}}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ev = ev_module()
    report = {"model": MODEL, "adapter": "NONE (original cached base)",
              "prompt_decode": "run_v2.py infer verbatim: apply_chat_template(num_images=1); mlx_generate(max_tokens=256, temperature=0.0, verbose=False)",
              "no_training": True, "no_prompt_tuning": True, "datasets": {}}
    for name, cfg in DATASETS.items():
        gold, prior = cfg["gold"], cfg["prior_raw"]
        phase = "frozen_" + name
        cmd = [PY, str(RUNV2), "infer", "--phase", phase, "--gold", str(gold), "--split", "test",
               "--out", str(OUT / (phase + "_raw.jsonl")),
               "--info", str(OUT / (phase + "_infer_info.json")), "--adapter", "none"]
        proc, dt = run(cmd, "infer:" + name)
        if proc.returncode != 0:
            raise RuntimeError("inference failed for " + name)
        cmd_s = [PY, str(EVAL), "score", "--gold", str(gold), "--pred", str(OUT / (phase + "_raw.jsonl")),
                 "--out", str(OUT / (phase + "_score.json")),
                 "--details-out", str(OUT / (phase + "_details.jsonl"))]
        ps, dts = run(cmd_s, "score:" + name)
        if ps.returncode != 0:
            raise RuntimeError("score failed for " + name)
        inf = json.loads((OUT / (phase + "_infer_info.json")).read_text(encoding="utf-8"))
        ids = [str(r["id"]) for r in read_jsonl(OUT / (phase + "_raw.jsonl"))]
        prior_ids = [str(r["id"]) for r in read_jsonl(prior)]
        met = metrics(phase, gold, ev)
        report["datasets"][name] = {"gold": str(gold), "gold_source": "results/gen3 inputs (read-only)",
                                    "infer_wall": round(dt, 3), "score_wall": round(dts, 3),
                                    "infer_info": inf, "metrics": met,
                                    "id_evidence": {"n_current": len(ids), "n_prior": len(prior_ids),
                                                    "same_order_and_ids": ids == prior_ids,
                                                    "same_set": set(ids) == set(prior_ids)}}
    write_json(OUT / "frozen_reference.json", report)
    (OUT / "reproducibility.log").write_text("\n".join(_log) + "\n", encoding="utf-8")
    lines = ["# Frozen base reference", "", "- Model: " + MODEL + " (no adapter)."]
    lines.append("- Inputs: exact read-only copies `results/gen3/inputs/test_scored.jsonl` (40) and `osm_scored.jsonl` (24); IDs verified against prior gen3 raw files.")
    lines.append("- Decode: " + report["prompt_decode"])
    for name, d in report["datasets"].items():
        m = d["metrics"]
        lines.append("")
        lines.append("## " + name)
        lines.append(json.dumps({"id_evidence": d["id_evidence"], "infer_wall": d["infer_wall"],
                                 "infer_peak_gb": d["infer_info"].get("mx_peak_gb"), "metrics": m},
                                ensure_ascii=False, indent=2))
    (OUT / "frozen_reference.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("FROZEN_DONE")


if __name__ == "__main__":
    main()
