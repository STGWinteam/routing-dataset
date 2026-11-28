#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Gen3 runner: matched control/contrast arms from Gen2 RANDOM; gated OSM stage.

Strict equality gates run BEFORE any training. `osm` is a separate frozen-model
stage and never influences training or selection. Writes ONLY results/gen3.
"""
from __future__ import annotations
import argparse
import collections
import importlib.util
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(".")
PY = "python3"
EVAL = ROOT / "src" / "evaluate.py"
RUNV2 = ROOT / "results" / "labelled_benchmark" / "run_v2.py"
GEN1 = ROOT / "results" / "labelled_benchmark" / "adapters" / "fresh_sft.safetensors"
GEN2_TARGETED = ROOT / "results" / "adaptive" / "adapters" / "gen2_targeted.safetensors"
GEN2_RANDOM = ROOT / "results" / "adaptive" / "adapters" / "gen2_random.safetensors"
START = GEN2_RANDOM
OUT = ROOT / "results" / "gen3"
TRAIN_CONTROL = ROOT / "data" / "contrast_gen3" / "train_control" / "dataset.jsonl"
TRAIN_CONTRAST = ROOT / "data" / "contrast_gen3" / "train_contrast" / "dataset.jsonl"
TEST = ROOT / "data" / "contrast_gen3" / "test" / "dataset.jsonl"
OSM_INDEP = ROOT / "data" / "osm_independent" / "dataset.jsonl"
MODEL = "mlx-community/Qwen3-VL-2B-Instruct-4bit"

ITERS = 30
MAX_ITERS = 36
MAX_MINUTES = 12
MAX_MEMORY_GB = 20
SEED = 11
MAX_TOKENS = 256
TEMPERATURE = 0.0

ENV = os.environ.copy()
ENV["HF_HUB_OFFLINE"] = "1"
ENV["TRANSFORMERS_OFFLINE"] = "1"

ADAPTERS = {
    "gen1": GEN1,
    "gen2_targeted": GEN2_TARGETED,
    "gen2_random": GEN2_RANDOM,
    "gen3_control": OUT / "adapters" / "gen3_control.safetensors",
    "gen3_contrast": OUT / "adapters" / "gen3_contrast.safetensors",
}

_log = []


def log(msg):
    line = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " " + str(msg)
    _log.append(line)
    print(line, flush=True)


def flush_log(name="gen3_log.txt"):
    (OUT / name).write_text("\n".join(_log) + "\n", encoding="utf-8")


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(path, rows):
    Path(path).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run(cmd, label):
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(ROOT), env=ENV, capture_output=True, text=True)
    dt = time.time() - t0
    log("%s: exit=%d wall=%.3fs cmd=%s" % (label, proc.returncode, dt, shlex.join(str(c) for c in cmd)))
    if proc.stdout.strip():
        log("%s stdout (last 1000): %s" % (label, proc.stdout.strip()[-1000:]))
    if proc.stderr.strip():
        log("%s stderr (last 1000): %s" % (label, proc.stderr.strip()[-1000:]))
    return proc, dt


def ev_module():
    spec = importlib.util.spec_from_file_location("eval_gen3", str(EVAL))
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    return ev


def validate_dataset(path, want_variants=None, want_split=None):
    base = Path(path).resolve().parent
    rows = read_jsonl(path)
    req = {"id", "district_id", "pair_id", "variant", "split", "image", "instruction", "target"}
    missing = [str(r.get("id")) for r in rows if not req <= set(r)]
    bad_target = [str(r.get("id")) for r in rows if not {"closed_edges", "deadline_updates"} <= set(r.get("target", {}))]
    missing_images = [str(r.get("id")) for r in rows if not (base / str(r.get("image", ""))).is_file()]
    variants = dict(collections.Counter(str(r.get("variant")) for r in rows))
    splits = dict(collections.Counter(str(r.get("split")) for r in rows))
    info = {"path": str(path), "rows": len(rows), "variants": variants, "splits": splits,
            "groups": len(set(str(r.get("pair_id")) for r in rows)),
            "missing_fields": missing[:10], "bad_target": bad_target[:10],
            "missing_images": missing_images[:10]}
    if missing or bad_target or missing_images:
        raise RuntimeError("schema/image validation failed for %s: %s" % (path, info))
    if want_split and set(splits) != {want_split}:
        raise RuntimeError("split validation failed for %s: expected only %s, got %s" % (path, want_split, splits))
    if want_variants and not set(want_variants) <= set(variants):
        raise RuntimeError("missing required variants in %s: %s" % (path, want_variants))
    return info


def arm_counts(rows):
    v = dict(collections.Counter(str(r.get("variant")) for r in rows))
    positive = sum(1 for r in rows if list((r.get("target") or {}).get("closed_edges", []) or []))
    return {"total": len(rows), "base_rows": v.get("base", 0), "road_rows": v.get("road", 0),
            "road_shift_rows": v.get("road_shift", 0), "deadline_rows": v.get("deadline", 0),
            "positive_closure_rows": positive, "variants": v}


def validate_synthetic():
    report = {"osm_access": "NONE in this stage", "starting_adapter": str(START),
              "policy": "strict equality gates; NO blind truncation"}
    c = validate_dataset(TRAIN_CONTROL, ("base", "road", "deadline"), "train")
    x = validate_dataset(TRAIN_CONTRAST, ("base", "road", "road_shift", "deadline"), "train")
    t = validate_dataset(TEST, ("base", "road", "road_shift", "deadline"), "test")
    report["train_control"] = c
    report["train_contrast"] = x
    report["test"] = t
    crows, xrows, trows = read_jsonl(TRAIN_CONTROL), read_jsonl(TRAIN_CONTRAST), read_jsonl(TEST)
    cc, xc = arm_counts(crows), arm_counts(xrows)
    report["arm_counts"] = {"control": cc, "contrast": xc}
    checks = {k: {"equal": cc[k] == xc[k], "control": cc[k], "contrast": xc[k]}
              for k in ("total", "base_rows", "deadline_rows", "positive_closure_rows")}
    report["strict_equality_checks"] = checks
    bad = [k for k, v in checks.items() if not v["equal"]]
    train_districts = set(str(r.get("district_id")) for r in crows + xrows)
    test_districts = set(str(r.get("district_id")) for r in trows)
    train_pairs = set(str(r.get("pair_id")) for r in crows + xrows)
    test_pairs = set(str(r.get("pair_id")) for r in trows)
    report["train_test_district_overlap"] = sorted(train_districts & test_districts)
    report["train_test_pair_overlap"] = sorted(train_pairs & test_pairs)
    if bad:
        raise RuntimeError("strict arm equality failed: %s; see gen3_input_validation.json" % bad)
    if report["train_test_district_overlap"] or report["train_test_pair_overlap"]:
        raise RuntimeError("train/test overlap detected; see gen3_input_validation.json")
    strat = {"available": False}
    mp = TEST.resolve().parent / "manifest.json"
    if mp.is_file():
        man = json.loads(mp.read_text(encoding="utf-8"))
        pg = man.get("per_group")
        if isinstance(pg, list):
            keys = set()
            for g in pg:
                if isinstance(g, dict):
                    keys.update(g.keys())
            strat = {"available": True, "manifest": str(mp), "groups": len(pg), "group_keys": sorted(keys)}
            for field in ("axis_class", "failure_class", "layout", "layout_class", "effect", "consequence_class", "arm"):
                vals = collections.Counter(str(g.get(field)) for g in pg if isinstance(g, dict) and field in g)
                if vals:
                    strat["by_" + field] = dict(vals)
            strat["scope"] = "test-group description only; NOT used for training, selection or prompt tuning"
    report["optional_test_stratification"] = strat
    write_json(OUT / "gen3_input_validation.json", report)
    return report


def normalize_split(path, out_name, force, base):
    rows = read_jsonl(path)
    original = dict(collections.Counter(str(r.get("split")) for r in rows))
    b = Path(base).resolve()
    missing = []
    for r in rows:
        r["split"] = force
        rel = str(r.get("image", ""))
        if rel:
            r["image_original"] = rel
            cand = (b / rel).resolve()
            if cand.is_file():
                r["image"] = str(cand)
            else:
                missing.append(str(r.get("id")))
    if missing:
        raise RuntimeError("missing images in %s: %s" % (path, missing[:10]))
    dest = OUT / "inputs" / out_name
    dest.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(dest, rows)
    return dest, original


def build_arm_data(arm):
    source = TRAIN_CONTROL if arm == "control" else TRAIN_CONTRAST
    rows = read_jsonl(source)
    if not rows:
        raise RuntimeError("empty arm dataset: " + str(source))
    picked = sorted(rows, key=lambda r: str(r["id"]))
    for r in picked:
        r["split"] = "train"
    dest = OUT / "inputs" / ("gen3_" + arm + "_train.jsonl")
    dest.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(dest, picked)
    sft = OUT / "sft" / arm
    sft.mkdir(parents=True, exist_ok=True)
    cmd = [PY, str(EVAL), "export-sft", "--gold", str(dest), "--out-dir", str(sft),
           "--split", "train", "--image-root", str(source.resolve().parent)]
    proc, dt = run(cmd, "export:gen3_" + arm)
    exported = len(read_jsonl(sft / "train.jsonl")) if (sft / "train.jsonl").exists() else 0
    if proc.returncode != 0 or exported != len(picked):
        raise RuntimeError("export-sft gen3_%s failed: exit=%d rows=%d expected=%d" % (arm, proc.returncode, exported, len(picked)))
    return {"source": str(source), "rows": len(rows), "rows_used": len(picked), "truncated": False,
            "train_ids": [r["id"] for r in picked], "counts": arm_counts(picked),
            "sft_dir": str(sft), "export_wall": round(dt, 3)}


def train_arm(arm, info):
    adapter = ADAPTERS["gen3_" + arm]
    adapter.parent.mkdir(parents=True, exist_ok=True)
    progress = OUT / ("progress_gen3_" + arm + ".jsonl")
    cmd = [PY, "-m", "mlx_vlm.train", "--task", "vlm", "--algorithm", "sft", "--model", MODEL,
           "--data", info["sft_dir"], "--train-split", "train", "--train-on-completions",
           "--batch-size", "1", "--gradient-accumulation-steps", "1", "--iters", str(ITERS),
           "--learning-rate", "1e-4", "--warmup-steps", "2", "--lora-rank", "8", "--lora-alpha", "16",
           "--steps-per-report", "5", "--steps-per-eval", "1000", "--steps-per-save", str(ITERS),
           "--max-seq-length", "4096", "--max-iters", str(MAX_ITERS),
           "--max-minutes", str(MAX_MINUTES), "--max-memory-gb", str(MAX_MEMORY_GB),
           "--seed", str(SEED), "--resume-adapter-file", str(START),
           "--progress-file", str(progress), "--adapter-file", str(adapter)]
    proc, dt = run(cmd, "train:gen3_" + arm)
    present = adapter.exists() and adapter.stat().st_size > 0
    recs = read_jsonl(progress) if progress.exists() else []
    tr = [r for r in recs if r.get("event") == "train"]
    mems = [r.get("active_memory_gb") for r in tr if r.get("active_memory_gb") is not None]
    peaks = [r.get("peak_memory") for r in tr if r.get("peak_memory") is not None]
    return {"arm": arm, "exit": proc.returncode, "wall": round(dt, 3), "adapter_exists": present,
            "adapter_bytes": adapter.stat().st_size if present else 0,
            "train_points": [(r.get("iteration"), r.get("train_loss")) for r in tr],
            "max_active_gb": max(mems) if mems else None, "max_peak_gb": max(peaks) if peaks else None,
            "cmd": shlex.join(str(c) for c in cmd)}


def infer_phase(phase, gold, adapter, split):
    cmd = [PY, str(RUNV2), "infer", "--phase", phase, "--gold", str(gold), "--split", split,
           "--out", str(OUT / (phase + "_raw.jsonl")),
           "--info", str(OUT / (phase + "_infer_info.json")), "--adapter", str(adapter)]
    proc, dt = run(cmd, "infer:" + phase)
    ip = OUT / (phase + "_infer_info.json")
    info = json.loads(ip.read_text(encoding="utf-8")) if ip.exists() else {}
    if proc.returncode != 0:
        raise RuntimeError("inference failed for " + phase)
    return {"wall": round(dt, 3), "info": info, "cmd": shlex.join(str(c) for c in cmd)}


def score_phase(phase, gold):
    cmd = [PY, str(EVAL), "score", "--gold", str(gold), "--pred", str(OUT / (phase + "_raw.jsonl")),
           "--out", str(OUT / (phase + "_score.json")),
           "--details-out", str(OUT / (phase + "_details.jsonl"))]
    proc, dt = run(cmd, "score:" + phase)
    if proc.returncode != 0:
        raise RuntimeError("score failed for " + phase)
    return {"wall": round(dt, 3), "cmd": shlex.join(str(c) for c in cmd)}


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
                    "gold_closed_edges": list(gt.edges) if gt else [], "pred_closed_edges": list(target.edges) if target else [],
                    "gold_deadline_updates": dict(gt.deadlines) if gt else {},
                    "pred_deadline_updates": dict(target.deadlines) if target else {},
                    "deadline_pred_empty": bool(target) and dict(target.deadlines) == {}})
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
            "pair_success_base_road": p["pair_success_base_road"],
            "pair_success_base_deadline": p["pair_success_base_deadline"],
            "triplet_all_correct": p["triplet_all_correct"],
            "both_positive_roads_exact": {
                "correct": sum(1 for d in both if d["road"]["joint"] and d["road_shift"]["joint"]),
                "total": len(both)},
            "both_positive_roads_closure_exact": {
                "correct": sum(1 for d in both if d["road"]["edges"] and d["road_shift"]["edges"]),
                "total": len(both)},
            "deadline_positive_retention": {"correct": sum(1 for x in dp if x["deadline"]), "total": len(dp)},
            "deadline_negative_retention": {"correct": sum(1 for x in dn if x["deadline_pred_empty"]), "total": len(dn)}}


def md_report(info, path, title):
    lines = ["# " + title, ""]
    lines.append("- Generated (UTC): " + time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    lines.append("- Model: " + MODEL + "; offline flags on; M4 Pro single GPU.")
    lines.append("- Prompt/decode reused verbatim from results/labelled_benchmark/run_v2.py infer (T=0, max_tokens=256); only adapter_path differs.")
    lines.append("- Caps: iters=%d (max %d), rank 8, alpha 16, batch 1, lr 1e-4, seed=%d, max_seq_length=4096, <=%d GB, <=%d min/arm." %
                 (ITERS, MAX_ITERS, SEED, MAX_MEMORY_GB, MAX_MINUTES))
    lines.append("- Strict equality gates (N, base, deadline, positive closures) and train/test disjointness were checked BEFORE training; no blind truncation.")
    for key, val in info.items():
        lines.append("")
        lines.append("## " + key)
        lines.append(json.dumps(val, ensure_ascii=False, indent=2))
    lines.append("")
    lines.append("- Train loss is train quality only, never test quality.")
    lines.append("- Invalid/truncated outputs are never repaired or counted correct.")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_synthetic():
    OUT.mkdir(parents=True, exist_ok=True)
    info = {"stage": "synthetic", "osm_access": "NONE", "errors": []}
    try:
        ev = ev_module()
        validation = validate_synthetic()
        info["input_validation"] = validation
        info["optional_test_stratification"] = validation.get("optional_test_stratification")
        a_control, a_contrast = build_arm_data("control"), build_arm_data("contrast")
        info["arm_data"] = {"control": a_control, "contrast": a_contrast}
        info["matched_n"] = a_control["rows_used"]
        info["training"] = {}
        for arm in ("control", "contrast"):
            t = train_arm(arm, info["arm_data"][arm])
            info["training"][arm] = t
            if not t["adapter_exists"]:
                info["errors"].append("adapter missing for arm " + arm)
        test_norm, orig = normalize_split(TEST, "test_scored.jsonl", "test", TEST.resolve().parent)
        info["test_original_splits"] = orig
        info["evaluation"] = {}
        for name in ("gen2_random", "gen3_control", "gen3_contrast"):
            if name.startswith("gen3_") and not ADAPTERS[name].exists():
                continue
            inf = infer_phase(name + "_synthetic", test_norm, ADAPTERS[name], "test")
            sc = score_phase(name + "_synthetic", test_norm)
            met = metrics(name + "_synthetic", test_norm, ev)
            info["evaluation"][name] = {"infer": inf, "score": sc, "metrics": met}
    except Exception as exc:
        msg = "%s: %s" % (type(exc).__name__, exc)
        info["errors"].append(msg)
        log("ERROR " + msg)
    finally:
        flush_log()
        write_json(OUT / "synthetic_comparison.json", info)
        md_report(info, OUT / "synthetic_comparison.md", "Gen3 matched-arm synthetic comparison")
    print("SYNTHETIC_DONE errors=%r" % info["errors"])
    return 0


def cmd_osm():
    if not (OUT / "synthetic_comparison.json").exists():
        raise SystemExit("osm stage requires frozen synthetic comparison first")
    if not OSM_INDEP.exists():
        raise SystemExit("independent OSM dataset absent")
    missing = [n for n in ADAPTERS if not ADAPTERS[n].exists()]
    if missing:
        raise SystemExit("adapters missing: " + ", ".join(missing))
    info = {"stage": "osm_frozen", "models_frozen": True,
            "no_osm_in_training_or_selection": True,
            "osm_overlap_by_construction": "no OSM rows used in any training, normalization, selection or prompt tuning",
            "errors": []}
    try:
        ev = ev_module()
        osm_norm, orig = normalize_split(OSM_INDEP, "osm_scored.jsonl", "test", OSM_INDEP.resolve().parent)
        info["osm_original_splits"] = orig
        info["evaluation"] = {}
        for name in ("gen1", "gen2_targeted", "gen2_random", "gen3_control", "gen3_contrast"):
            inf = infer_phase(name + "_osm", osm_norm, ADAPTERS[name], "test")
            sc = score_phase(name + "_osm", osm_norm)
            met = metrics(name + "_osm", osm_norm, ev)
            info["evaluation"][name] = {"infer": inf, "score": sc, "metrics": met}
    except Exception as exc:
        msg = "%s: %s" % (type(exc).__name__, exc)
        info["errors"].append(msg)
        log("ERROR " + msg)
    finally:
        flush_log("gen3_osm_log.txt")
        write_json(OUT / "osm_comparison.json", info)
        md_report(info, OUT / "osm_comparison.md", "Independent Russian OSM frozen-model comparison")
    print("OSM_DONE errors=%r" % info["errors"])
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("synthetic")
    p.set_defaults(func=lambda a: cmd_synthetic())
    p = sub.add_parser("osm")
    p.set_defaults(func=lambda a: cmd_osm())
    args = ap.parse_args()
    if not hasattr(args, "func"):
        ap.print_help()
        return 2
    return args.func(args) or 0


if __name__ == "__main__":
    sys.exit(main())
