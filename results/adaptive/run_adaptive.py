#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Adaptive Gen2 runner: two matched arms continued from Gen1, common dev eval.

`dev` is the only stage run before lead selection. `final` is strictly gated by
an explicit --selected argument after approval. Writes ONLY results/adaptive.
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
DATA = ROOT / "data" / "adaptive"
OUT = ROOT / "results" / "adaptive"
TRAIN = DATA / "train_gen2" / "dataset.jsonl"
DEV = DATA / "dev" / "dataset.jsonl"
FINAL = DATA / "final" / "dataset.jsonl"
OSM = ROOT / "data" / "osm_labelled_demo" / "dataset.jsonl"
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
    "gen2_targeted": OUT / "adapters" / "gen2_targeted.safetensors",
    "gen2_random": OUT / "adapters" / "gen2_random.safetensors",
}

_log = []


def log(msg):
    line = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " " + str(msg)
    _log.append(line)
    print(line, flush=True)


def flush_log(name="adaptive_log.txt"):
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
        log("%s stdout (last 1200): %s" % (label, proc.stdout.strip()[-1200:]))
    if proc.stderr.strip():
        log("%s stderr (last 1200): %s" % (label, proc.stderr.strip()[-1200:]))
    return proc, dt


def ev_module():
    spec = importlib.util.spec_from_file_location("eval_adaptive", str(EVAL))
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    return ev


def canon_arm(value):
    x = str(value).lower()
    if "target" in x:
        return "targeted"
    if "random" in x:
        return "random"
    return str(value)


def validate_inputs():
    report = {"paths": {str(k): str(v) for k, v in
                        {"train": TRAIN, "dev": DEV, "manifest_dir": TRAIN.parent}.items()},
              "present": {"train": TRAIN.exists(), "dev": DEV.exists()}}
    if not TRAIN.exists() or not DEV.exists():
        report["error"] = "required adaptive dataset(s) absent"
        write_json(OUT / "input_validation.json", report)
        raise RuntimeError(report["error"])
    manifest_candidates = [TRAIN.parent / "manifest.json", DATA / "manifest.json"]
    mp = next((p for p in manifest_candidates if p.exists()), None)
    report["manifest_path"] = str(mp) if mp else None
    if mp is None:
        report["error"] = "manifest.json not found"
        write_json(OUT / "input_validation.json", report)
        raise RuntimeError(report["error"])
    payload = json.loads(mp.read_text(encoding="utf-8"))
    report["manifest_top_keys"] = list(payload.keys())
    pg = payload.get("per_group")
    key = "per_group"
    if pg is None:
        for k, v in payload.items():
            if isinstance(v, list) and v and isinstance(v[0], dict) and "id" in v[0] and "arm" in v[0]:
                pg, key = v, k
                break
    report["per_group_key"] = key
    if not isinstance(pg, list) or not pg:
        report["error"] = "no per_group list of {id, arm} found"
        write_json(OUT / "input_validation.json", report)
        raise RuntimeError(report["error"])
    groups = {str(g["id"]): g["arm"] for g in pg if isinstance(g, dict) and "id" in g and "arm" in g}
    report["group_count"] = len(groups)
    report["raw_arm_labels"] = dict(collections.Counter(str(v) for v in groups.values()))
    rows = read_jsonl(TRAIN)
    report["train_rows"] = len(rows)

    def row_group(row):
        for k in ("group_id", "pair_id", "district_id"):
            v = row.get(k)
            if v is None:
                continue
            s = str(v)
            if s in groups:
                return s
            if s.endswith("-pair") and s[:-5] in groups:
                return s[:-5]
        return None

    unresolved = [str(r.get("id")) for r in rows if row_group(r) is None]
    report["unresolved_count"] = len(unresolved)
    report["unresolved_ids_sample"] = unresolved[:20]
    by_arm = collections.Counter(canon_arm(groups[row_group(r)]) for r in rows if row_group(r))
    report["rows_by_arm"] = dict(by_arm)
    write_json(OUT / "input_validation.json", report)
    if unresolved or set(by_arm) != {"targeted", "random"}:
        raise RuntimeError("arm mapping ambiguous; see input_validation.json")
    return groups, row_group, report


def normalize_split(path, out_name, force):
    rows = read_jsonl(path)
    original = dict(collections.Counter(str(r.get("split")) for r in rows))
    s = str(path)
    default_root = DEV.parent if "dev" in s else (FINAL.parent if "final" in s else Path(path).resolve().parent)
    base = Path(default_root).resolve()
    missing = []
    for r in rows:
        r["split"] = force
        rel = str(r.get("image", ""))
        if rel:
            r["image_original"] = rel
            cand = (base / rel).resolve()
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


def build_arm_data(groups, row_group):
    rows = read_jsonl(TRAIN)
    by_arm = collections.defaultdict(list)
    for r in rows:
        g = row_group(r)
        if g is not None:
            by_arm[canon_arm(groups[g])].append(r)
    counts = {k: len(v) for k, v in by_arm.items()}
    n = min(counts.values())
    out = {}
    for arm in ("targeted", "random"):
        picked = sorted(by_arm[arm], key=lambda r: str(r["id"]))[:n]
        for r in picked:
            r["split"] = "train"
        src = OUT / "inputs" / ("gen2_" + arm + "_train.jsonl")
        src.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(src, picked)
        sft = OUT / "sft" / arm
        sft.mkdir(parents=True, exist_ok=True)
        cmd = [PY, str(EVAL), "export-sft", "--gold", str(src), "--out-dir", str(sft),
               "--split", "train", "--image-root", str(TRAIN.parent)]
        proc, dt = run(cmd, "export:" + arm)
        exported = len(read_jsonl(sft / "train.jsonl")) if (sft / "train.jsonl").exists() else 0
        if proc.returncode != 0 or exported != n:
            raise RuntimeError("export-sft %s failed: exit=%d rows=%d expected=%d" % (arm, proc.returncode, exported, n))
        out[arm] = {"rows_available": counts[arm], "rows_used": n, "train_ids": [r["id"] for r in picked],
                    "sft_dir": str(sft), "export_wall": round(dt, 3), "image_root": str(TRAIN.parent)}
    return out, n


def train_arm(arm, info):
    adapter = ADAPTERS["gen2_" + arm]
    adapter.parent.mkdir(parents=True, exist_ok=True)
    progress = OUT / ("progress_gen2_" + arm + ".jsonl")
    cmd = [PY, "-m", "mlx_vlm.train", "--task", "vlm", "--algorithm", "sft", "--model", MODEL,
           "--data", info["sft_dir"], "--train-split", "train", "--train-on-completions",
           "--batch-size", "1", "--gradient-accumulation-steps", "1", "--iters", str(ITERS),
           "--learning-rate", "1e-4", "--warmup-steps", "2", "--lora-rank", "8", "--lora-alpha", "16",
           "--steps-per-report", "5", "--steps-per-eval", "1000", "--steps-per-save", str(ITERS),
           "--max-seq-length", "4096", "--max-iters", str(MAX_ITERS),
           "--max-minutes", str(MAX_MINUTES), "--max-memory-gb", str(MAX_MEMORY_GB),
           "--seed", str(SEED), "--resume-adapter-file", str(GEN1),
           "--progress-file", str(progress), "--adapter-file", str(adapter)]
    proc, dt = run(cmd, "train:gen2_" + arm)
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
                    "gold_closed_edges": list(gt.edges) if gt else [],
                    "pred_closed_edges": list(target.edges) if target else [],
                    "gold_deadline_updates": dict(gt.deadlines) if gt else {},
                    "pred_deadline_updates": dict(target.deadlines) if target else {},
                    "deadline_pred_empty": bool(target) and dict(target.deadlines) == {}})
    write_jsonl(OUT / (phase + "_structured.jsonl"), per)
    rep = json.loads((OUT / (phase + "_score.json")).read_text(encoding="utf-8"))
    dp = [x for x in per if x["variant"] == "deadline" and x["gold_deadline_updates"]]
    dn = [x for x in per if x["variant"] in ("base", "road") and not x["gold_deadline_updates"]]
    return {"n_rows": len(rows), "status_breakdown": dict(status),
            "valid": rep["overall"]["valid"], "joint_exact": rep["overall"]["joint_exact"],
            "edges_multiset": rep["overall"]["edges_multiset"], "deadlines_exact": rep["overall"]["deadlines_exact"],
            "by_variant_joint": {k: v["joint_exact"] for k, v in rep["by_variant"].items()},
            "road_exact": sum(1 for d in by_pair.values() if d.get("road", {}).get("joint")),
            "road_pair_success": {"correct": sum(1 for d in by_pair.values() if d.get("base", {}).get("joint") and d.get("road", {}).get("joint")), "total": len(by_pair)},
            "deadline_positive_retention": {"correct": sum(1 for x in dp if x["deadline"]), "total": len(dp)},
            "deadline_negative_retention": {"correct": sum(1 for x in dn if x["deadline_pred_empty"]), "total": len(dn)},
            "closure_exact_on_road": sum(1 for x in per if x["variant"] == "road" and x["edges"])}


def md_report(info, path, title):
    lines = ["# " + title, ""]
    lines.append("- Generated (UTC): " + time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    lines.append("- Model: " + MODEL + "; offline flags HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE=1")
    lines.append("- Prompt/decode: reused verbatim from results/labelled_benchmark/run_v2.py `infer` (T=0, max_tokens=256); only adapter_path differs.")
    lines.append("- Caps: iters=%d (max %d), rank 8, alpha 16, batch 1, lr 1e-4, seed=%d, max_seq_length=4096, <=%d GB, <=%d min/arm." %
                 (ITERS, MAX_ITERS, SEED, MAX_MEMORY_GB, MAX_MINUTES))
    for key, val in info.items():
        lines.append("")
        lines.append("## " + key)
        lines.append(json.dumps(val, ensure_ascii=False, indent=2))
    lines.append("")
    lines.append("- Loss values above are TRAIN quality only and are never presented as test quality.")
    lines.append("- Invalid/truncated responses are never repaired or counted correct.")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_dev():
    OUT.mkdir(parents=True, exist_ok=True)
    info = {"stage": "dev", "errors": []}
    try:
        ev = ev_module()
        groups, row_group, validation = validate_inputs()
        info["input_validation"] = validation
        armdata, n = build_arm_data(groups, row_group)
        info["arm_data"] = armdata
        info["matched_n"] = n
        info["training"] = {}
        for arm in ("targeted", "random"):
            t = train_arm(arm, armdata[arm])
            info["training"][arm] = t
            if not t["adapter_exists"]:
                info["errors"].append("adapter missing for arm " + arm)
        dev_norm, orig = normalize_split(DEV, "dev_scored.jsonl", "test")
        info["dev_original_splits"] = orig
        info["dev"] = {}
        for name in ("gen1", "gen2_targeted", "gen2_random"):
            if name != "gen1" and not ADAPTERS[name].exists():
                continue
            inf = infer_phase(name + "_dev", dev_norm, ADAPTERS[name], "test")
            sc = score_phase(name + "_dev", dev_norm)
            met = metrics(name + "_dev", dev_norm, ev)
            info["dev"][name] = {"infer": inf, "score": sc, "metrics": met}
    except Exception as exc:
        msg = "%s: %s" % (type(exc).__name__, exc)
        info["errors"].append(msg)
        log("ERROR " + msg)
    finally:
        flush_log()
        write_json(OUT / "dev_comparison.json", info)
        md_report(info, OUT / "dev_comparison.md", "Gen2 matched-arm dev comparison")
    print("DEV_DONE errors=%r" % info["errors"])
    return 0


def cmd_final(args):
    if args.selected not in ("gen1", "gen2_targeted", "gen2_random"):
        raise SystemExit("final requires --selected gen1|gen2_targeted|gen2_random")
    if not FINAL.exists():
        raise SystemExit("final dataset absent")
    OUT.mkdir(parents=True, exist_ok=True)
    info = {"stage": "final", "selected": args.selected, "errors": []}
    try:
        ev = ev_module()
        final_norm, orig = normalize_split(FINAL, "final_scored.jsonl", "test")
        info["final_original_splits"] = orig
        info["final"] = {}
        for name in ("gen1", "gen2_targeted", "gen2_random"):
            inf = infer_phase(name + "_final", final_norm, ADAPTERS[name], "test")
            sc = score_phase(name + "_final", final_norm)
            met = metrics(name + "_final", final_norm, ev)
            info["final"][name] = {"infer": inf, "score": sc, "metrics": met}
        info["osm_retest"] = {}
        for name in ("gen1", "gen2_targeted", "gen2_random"):
            inf = infer_phase(name + "_osm", OSM, ADAPTERS[name], "test")
            sc = score_phase(name + "_osm", OSM)
            met = metrics(name + "_osm", OSM, ev)
            info["osm_retest"][name] = {"infer": inf, "score": sc, "metrics": met}
    except Exception as exc:
        msg = "%s: %s" % (type(exc).__name__, exc)
        info["errors"].append(msg)
        log("ERROR " + msg)
    finally:
        flush_log("final_log.txt")
        write_json(OUT / "final_comparison.json", info)
        md_report(info, OUT / "final_comparison.md", "Gen1 vs selected adapter on sealed final + OSM retest")
    print("FINAL_DONE errors=%r" % info["errors"])
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("dev")
    p.set_defaults(func=lambda a: cmd_dev())
    p = sub.add_parser("final")
    p.add_argument("--selected", required=True)
    p.set_defaults(func=cmd_final)
    args = ap.parse_args()
    if not hasattr(args, "func"):
        ap.print_help()
        return 2
    return args.func(args) or 0


if __name__ == "__main__":
    sys.exit(main())
