#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Final main local M4 Pro V2 experiment.

Frozen cached 4-bit Qwen3-VL-2B vs a FRESH local LoRA trained ONLY on the 75
synthetic training rows of data/labelled_demo/dataset.jsonl. Identical T=0
prompt/decode on two V2 holdouts: synthetic test (18 rows) and OSM Russia-only
test (12 rows), BEFORE and AFTER training.

Writes ONLY inside results/labelled_benchmark; reads src/ and data/ read-only.
No cloud, no source/data edits, no old adapter, no tuning on held-out data.
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import os
import resource
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(".")
PY = "python3"
EVAL = ROOT / "src" / "evaluate.py"
ROUTING = ROOT / "src" / "routing.py"
SYN = ROOT / "data" / "labelled_demo" / "dataset.jsonl"
OSM = ROOT / "data" / "osm_labelled_demo" / "dataset.jsonl"
OUT = ROOT / "results" / "labelled_benchmark"
SFT_DIR = OUT / "sft_train"
ADAPTER = OUT / "adapters" / "fresh_sft.safetensors"
PROGRESS = OUT / "progress.jsonl"
LOG = OUT / "run_log.txt"
REPORT = OUT / "reproducibility.md"
SUMMARY = OUT / "summary_counts.json"

MODEL = "mlx-community/Qwen3-VL-2B-Instruct-4bit"
ITERS = 50
MAX_ITERS = 60
MAX_TOKENS = 256
TEMPERATURE = 0.0

ENV = os.environ.copy()
ENV["HF_HUB_OFFLINE"] = "1"
ENV["TRANSFORMERS_OFFLINE"] = "1"

_log_lines = []


def log(msg):
    line = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " " + str(msg)
    _log_lines.append(line)
    print(line, flush=True)


def flush_log():
    LOG.write_text("\n".join(_log_lines) + "\n", encoding="utf-8")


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
        log("%s stdout (last 2000): %s" % (label, proc.stdout.strip()[-2000:]))
    if proc.stderr.strip():
        log("%s stderr (last 2000): %s" % (label, proc.stderr.strip()[-2000:]))
    return proc, dt


# ---------- inference (subprocess: one model load per phase) ----------
def cmd_infer(args):
    import mlx.core as mx
    import mlx_vlm
    from mlx_vlm import load, generate as mlx_generate
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config

    rows = [r for r in read_jsonl(args.gold) if r.get("split") == args.split]
    img_parent = Path(args.gold).resolve().parent
    load_kwargs = {}
    if args.adapter and args.adapter.lower() != "none":
        load_kwargs["adapter_path"] = args.adapter
    log("infer phase=%s rows=%d adapter=%s" % (args.phase, len(rows), load_kwargs.get("adapter_path", "none")))
    t0 = time.time()
    model, processor = load(MODEL, **load_kwargs)
    config = load_config(MODEL)
    preds, failures = [], []
    for row in rows:
        img = (img_parent / str(row["image"])).resolve()
        if not img.is_file():
            failures.append({"id": row["id"], "error": "missing image: %s" % img})
            preds.append({"id": row["id"], "prediction": ""})
            continue
        try:
            prompt = str(row["instruction"])
            formatted = apply_chat_template(processor, config, prompt, num_images=1)
            result = mlx_generate(model, processor, formatted, [str(img)],
                                  max_tokens=MAX_TOKENS, temperature=TEMPERATURE, verbose=False)
            text = getattr(result, "text", result)
            if isinstance(text, list):
                text = text[-1] if text else ""
            prediction = str(text)
        except Exception as exc:
            failures.append({"id": row["id"], "error": "%s: %s" % (type(exc).__name__, exc)})
            prediction = ""
        preds.append({"id": row["id"], "prediction": prediction})
    dt = time.time() - t0
    write_jsonl(args.out, preds)
    info = {
        "phase": args.phase, "gold": str(args.gold), "split": args.split, "n_rows": len(rows),
        "model": MODEL, "adapter": load_kwargs.get("adapter_path", None),
        "max_tokens": MAX_TOKENS, "temperature": TEMPERATURE,
        "prompt": "apply_chat_template(processor, config, instruction, num_images=1) -- identical to evaluate.py predict",
        "decode": "mlx_generate(model, processor, formatted, [image], max_tokens=256, temperature=0.0, verbose=False)",
        "wall_seconds": round(dt, 3),
        "mx_peak_gb": round(mx.get_peak_memory() / 1e9, 3),
        "rss_peak_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 3),
        "python": sys.version.split()[0], "mlx_vlm_version": getattr(mlx_vlm, "__version__", "?"),
        "failures": failures,
    }
    write_json(args.info, info)
    log("infer phase=%s DONE wall=%.3fs mx_peak=%.3fGB failures=%d" % (args.phase, dt, info["mx_peak_gb"], len(failures)))


def ev_module():
    spec = importlib.util.spec_from_file_location("eval_mod_v2", str(EVAL))
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    return ev


def stage_export():
    log("STAGE export-sft START")
    cmd = [PY, str(EVAL), "export-sft", "--gold", str(SYN), "--out-dir", str(SFT_DIR), "--split", "train"]
    proc, dt = run(cmd, "export-sft")
    f = SFT_DIR / "train.jsonl"
    n = len(read_jsonl(f)) if f.exists() else 0
    log("STAGE export-sft END rows=%d exit=%d wall=%.3fs" % (n, proc.returncode, dt))
    if proc.returncode != 0 or n != 75:
        raise RuntimeError("export-sft wrong: exit=%d rows=%d (expected 75)" % (proc.returncode, n))
    return {"exit": proc.returncode, "wall": dt, "rows": n, "cmd": shlex.join(str(c) for c in cmd)}


def stage_train():
    log("STAGE train START")
    ADAPTER.parent.mkdir(parents=True, exist_ok=True)
    cmd = [PY, "-m", "mlx_vlm.train",
           "--task", "vlm", "--algorithm", "sft", "--model", MODEL,
           "--data", str(SFT_DIR), "--train-split", "train", "--train-on-completions",
           "--batch-size", "1", "--gradient-accumulation-steps", "1",
           "--iters", str(ITERS), "--learning-rate", "1e-4", "--warmup-steps", "2",
           "--lora-rank", "8", "--lora-alpha", "16",
           "--steps-per-report", "5", "--steps-per-eval", "1000", "--steps-per-save", str(ITERS),
           "--max-seq-length", "4096",
           "--max-iters", str(MAX_ITERS), "--max-minutes", "12", "--max-memory-gb", "20",
           "--progress-file", str(PROGRESS), "--adapter-file", str(ADAPTER)]
    proc, dt = run(cmd, "train")
    present = ADAPTER.exists() and ADAPTER.stat().st_size > 0
    size = ADAPTER.stat().st_size if present else 0
    log("STAGE train END exit=%d wall=%.3fs adapter_bytes=%d" % (proc.returncode, dt, size))
    if proc.returncode != 0 or not present:
        raise RuntimeError("training failed: exit=%d adapter_present=%s" % (proc.returncode, present))
    recs = read_jsonl(PROGRESS) if PROGRESS.exists() else []
    tr = [r for r in recs if r.get("event") == "train"]
    mems = [r.get("active_memory_gb") for r in tr if r.get("active_memory_gb") is not None]
    peaks = [r.get("peak_memory") for r in tr if r.get("peak_memory") is not None]
    return {"exit": proc.returncode, "wall": dt, "adapter_bytes": size,
            "cmd": shlex.join(str(c) for c in cmd),
            "train_reports": len(tr), "train_loss_first": tr[0].get("train_loss") if tr else None,
            "train_loss_last": tr[-1].get("train_loss") if tr else None,
            "active_memory_gb_max": max(mems) if mems else None,
            "peak_memory_gb_max": max(peaks) if peaks else None,
            "progress_events": len(recs)}


def stage_infer(phase, gold, split, adapter, out_stem):
    log("STAGE infer %s START" % phase)
    cmd = [PY, str(Path(__file__).resolve()), "infer", "--phase", phase,
           "--gold", str(gold), "--split", split, "--out", str(OUT / (out_stem + "_raw.jsonl")),
           "--info", str(OUT / (out_stem + "_infer_info.json")), "--adapter", adapter]
    proc, dt = run(cmd, "infer:" + phase)
    ip = OUT / (out_stem + "_infer_info.json")
    info = json.loads(ip.read_text(encoding="utf-8")) if ip.exists() else {}
    log("STAGE infer %s END exit=%d wall=%.3fs" % (phase, proc.returncode, dt))
    if proc.returncode != 0:
        raise RuntimeError("inference phase %s failed (exit=%d)" % (phase, proc.returncode))
    return {"exit": proc.returncode, "orchestrator_wall": dt, "info": info, "cmd": shlex.join(str(c) for c in cmd)}


def stage_score(phase, gold, pred_stem):
    log("STAGE score %s START" % phase)
    pred = OUT / (pred_stem + "_raw.jsonl")
    report_p = OUT / (phase + "_score.json")
    details_p = OUT / (phase + "_details.jsonl")
    stdout_p = OUT / (phase + "_score_stdout.json")
    split = "train" if "train" in phase else "test"
    cmd = [PY, str(EVAL), "score", "--gold", str(gold), "--pred", str(pred),
           "--split", split, "--out", str(report_p), "--details-out", str(details_p)]
    proc, dt = run(cmd, "score:" + phase)
    if proc.stdout.strip():
        stdout_p.write_text(proc.stdout, encoding="utf-8")
    if proc.returncode != 0 or not report_p.exists():
        raise RuntimeError("score failed for %s (exit=%d)" % (phase, proc.returncode))
    log("STAGE score %s END exit=%d wall=%.3fs" % (phase, proc.returncode, dt))
    return {"wall": dt, "cmd": shlex.join(str(c) for c in cmd), "report": json.loads(report_p.read_text(encoding="utf-8"))}


def stage_structured(phase, gold, pred_stem, ev):
    rows = [r for r in read_jsonl(gold) if r.get("split") == ("train" if "train" in phase else "test")]
    preds = read_jsonl(OUT / (pred_stem + "_raw.jsonl"))
    pmap = {str(p["id"]): p.get("prediction") for p in preds}
    out = []
    for row in rows:
        raw = pmap.get(str(row["id"]), None)
        target, status = ev.parse_prediction(raw, strict=False)
        gt, _ = ev.normalize_target(row.get("target"), strict=False)
        gce = list(gt.edges) if gt else []
        gdu = dict(gt.deadlines) if gt else {}
        pce = list(target.edges) if target else []
        pdu = dict(target.deadlines) if target else {}
        rec = {
            "id": row["id"], "pair_id": row["pair_id"], "variant": row["variant"], "split": row["split"],
            "status": status, "valid_json": status == "ok",
            "answer_produced": isinstance(raw, str) and len(raw.strip()) > 0,
            "gold_closed_edges": gce, "pred_closed_edges": pce,
            "closure_multiset_exact": bool(target) and collections.Counter(pce) == collections.Counter(gce),
            "closure_id_exact_ordered": bool(target) and pce == gce,
            "gold_deadline_updates": gdu, "pred_deadline_updates": pdu,
            "deadline_exact": bool(target) and pdu == gdu,
            "is_closure_positive": len(gce) > 0,
            "is_deadline_positive": len(gdu) > 0,
            "raw_preview": (raw[:400] if isinstance(raw, str) else raw),
        }
        s = (raw or "").strip() if isinstance(raw, str) else ""
        rec["suspected_truncated"] = ("{" in s and s.count("{") > s.count("}"))
        out.append(rec)
    write_jsonl(OUT / (phase + "_structured.jsonl"), out)
    return out


def stage_routing(phase, gold, pred_stem, ev):
    # Only valid predictions become model edits; invalid output is NEVER
    # substituted with an identity/no-edit answer.
    rows = [r for r in read_jsonl(gold) if r.get("split") == "test"]
    preds = read_jsonl(OUT / (pred_stem + "_raw.jsonl"))
    pmap = {str(p["id"]): p.get("prediction") for p in preds}
    valid, invalid_ids = [], []
    for row in rows:
        raw = pmap.get(str(row["id"]), None)
        _, status = ev.parse_prediction(raw, strict=False)
        if status == "ok":
            valid.append({"id": row["id"], "prediction": raw})
        else:
            invalid_ids.append(row["id"])
    result = {
        "phase": phase, "routing_script": "src/routing.py",
        "heuristic": "deterministic greedy cheapest-insertion; feasible construction, NOT a proven optimum",
        "model_edits_source": "only predictions that parse as valid JSON via evaluate.parse_prediction",
        "valid_predictions_used": len(valid), "invalid_predictions_excluded": len(invalid_ids),
        "invalid_ids": invalid_ids,
    }
    if not valid:
        result["note"] = "routing omitted for model edits: no valid model answers in this phase"
        write_json(OUT / (phase + "_routing_aggregate.json"), result)
        log("ROUTING %s omitted (no valid predictions)" % phase)
        return result
    vp = OUT / (phase + "_valid_preds.jsonl")
    write_jsonl(vp, valid)
    rj = OUT / (phase + "_routing.json")
    cmd = [PY, str(ROUTING), str(gold), "--predictions", str(vp), "--json", "--out", str(rj)]
    proc, dt = run(cmd, "routing:" + phase)
    result["wall_seconds"] = round(dt, 3)
    result["exit"] = proc.returncode
    result["cmd"] = shlex.join(str(c) for c in cmd)
    if proc.returncode != 0 or not rj.exists():
        result["note"] = "routing failed; see run_log.txt"
        write_json(OUT / (phase + "_routing_aggregate.json"), result)
        return result
    payload = json.loads(rj.read_text(encoding="utf-8"))
    result["unmatched_prediction_ids"] = payload.get("unmatched_prediction_ids", [])

    def agg(e):
        return {"status": e.get("status"), "orders_total": e.get("orders_total"),
                "orders_served": e.get("orders_served"),
                "disconnected_legs": len(e.get("disconnected_legs", [])),
                "missed_windows": len(e.get("missed_windows", [])),
                "unreached_orders": len(e.get("unreached_orders", [])),
                "unserved_orders": len(e.get("unserved_orders", [])),
                "coverage_issue": e.get("coverage_issue")}

    def total(items):
        return {"n_rows": len(items), "feasible": sum(1 for x in items if x["status"] == "feasible"),
                "orders_total": sum(x["orders_total"] or 0 for x in items),
                "orders_served": sum(x["orders_served"] or 0 for x in items),
                "disconnected_legs": sum(x["disconnected_legs"] for x in items),
                "missed_windows": sum(x["missed_windows"] for x in items),
                "unreached_orders": sum(x["unreached_orders"] for x in items),
                "unserved_orders": sum(x["unserved_orders"] for x in items)}

    baselines, models, per_row = [], [], []
    variant_by_id = {str(r["id"]): r["variant"] for r in rows}
    for rep in payload.get("reports", []):
        b = agg(rep["baseline_under_truth"])
        baselines.append(b)
        for p in rep.get("predictions", []):
            m = agg(p["evaluation_under_truth"])
            models.append(m)
            per_row.append({"id": rep["scenario_id"],
                            "variant": variant_by_id.get(str(rep["scenario_id"]), "?"),
                            "model_edits": p["prediction"], "baseline_under_true_graph": b,
                            "valid_model_edits_under_true_graph": m,
                            "prediction_error": p.get("prediction_error")})
    result["baseline_no_edits_under_true_graph"] = total(baselines)
    result["valid_model_edits_under_true_graph"] = total(models)
    result["per_row"] = per_row
    result["note"] = ("baseline = plan on the unmodified (true) graph, evaluated under ground truth; "
                      "model = plan under VALID predicted edits, evaluated under the same ground truth. "
                      "Invalid outputs excluded, never substituted as no-edit answers.")
    write_json(OUT / (phase + "_routing_aggregate.json"), result)
    log("ROUTING %s baseline_feasible=%d/%d model_feasible=%d/%d" %
        (phase, result["baseline_no_edits_under_true_graph"]["feasible"], len(baselines),
         result["valid_model_edits_under_true_graph"]["feasible"], len(models)))
    return result


def summarize(info):
    out = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "config": {"model": MODEL, "max_tokens": MAX_TOKENS, "temperature": TEMPERATURE,
                      "iters": ITERS, "max_iters": MAX_ITERS, "lora_rank": 8, "lora_alpha": 16,
                      "batch_size": 1, "learning_rate": 1e-4,
                      "train_rows": info.get("export", {}).get("rows"),
                      "adapter_path": str(ADAPTER), "fresh_adapter": True,
                      "training_data": "data/labelled_demo/dataset.jsonl split=train ONLY (75 rows); no OSM, no previous adapter"},
           "phases": {}}
    for phase, d in info.get("phases", {}).items():
        p = {"infer": d.get("info", {}), "structured": info.get("structured", {}).get(phase)}
        if phase in info.get("scores", {}):
            rep = info["scores"][phase]["report"]
            p["score"] = {"overall": rep["overall"], "by_variant": rep["by_variant"],
                          "paired": rep["paired"], "counts": rep["counts"]}
        if phase in info.get("routing", {}):
            p["routing"] = {k: v for k, v in info["routing"][phase].items() if k != "per_row"}
        out["phases"][phase] = p
    if "train" in info:
        out["train"] = dict(info["train"])
    out["errors"] = info.get("errors", [])
    return out


def write_report(info, errors):
    L = []
    a = L.append
    a("# V2 final local experiment — frozen model vs fresh local QLoRA")
    a("")
    a("- Generated (UTC): " + time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    a("- Hardware: Apple M4 Pro, macOS arm64, 24 GB unified memory (hw.memsize=25769803776).")
    v = None
    for d in info.get("phases", {}).values():
        v = d.get("info", {}).get("mlx_vlm_version")
        if v:
            break
    a("- Python: " + sys.version.split()[0] + " at " + PY + "; mlx_vlm " + str(v))
    a("- Model: %s, cached 4-bit weights; HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1 (no network/cloud)." % MODEL)
    a("- Holdout A (synthetic): data/labelled_demo/dataset.jsonl split=test = 18 rows (6 pair_ids x 3 variants; districts 31-36).")
    a("- Holdout B (OSM Russia-only): data/osm_labelled_demo/dataset.jsonl split=test = 12 rows (4 pair_ids x 3 variants; osm-moscow-district, osm-moscow-tertiary, osm-spb-center, osm-kazan-center).")
    a("- Fresh adapter trained on 75 synthetic train rows ONLY (data/labelled_demo split=train, districts 01-25). OSM never trained on; no old adapter loaded.")
    a("- Training caps: %d iters (max %d), rank 8, alpha 16, batch 1, lr 1e-4, <=12 min, <=20 GB MLX memory." % (ITERS, MAX_ITERS))
    a("- BEFORE and AFTER use byte-identical prompt/decode: apply_chat_template(processor, config, instruction, num_images=1); mlx_generate(..., max_tokens=256, temperature=0.0, verbose=False). Only `adapter_path` differs.")
    a("")
    a("## Commands")
    for key in ("export", "train"):
        if key in info and info[key].get("cmd"):
            a("- %s: `%s`" % (key, info[key]["cmd"]))
    for phase, d in info.get("phases", {}).items():
        if d.get("cmd"):
            a("- infer %s: `%s`" % (phase, d["cmd"]))
    for phase, d in info.get("scores", {}).items():
        if d.get("cmd"):
            a("- score %s: `%s`" % (phase, d["cmd"]))
    for phase, d in info.get("routing", {}).items():
        if d.get("cmd"):
            a("- routing %s: `%s`" % (phase, d["cmd"]))
    a("")
    a("## Wall time and peak memory")
    if "train" in info:
        t = info["train"]
        a("- train wall: %.3f s; adapter bytes: %d; train reports: %s; max active MLX mem: %s GB; max reported peak mem: %s GB" %
          (t.get("wall", 0), t.get("adapter_bytes", 0), t.get("train_reports"),
           t.get("active_memory_gb_max"), t.get("peak_memory_gb_max")))
    for phase, d in info.get("phases", {}).items():
        ii = d.get("info", {})
        a("- infer %s: wall=%s s, mx_peak=%s GB, rss_peak=%s GB, rows=%s, failures=%s" %
          (phase, ii.get("wall_seconds"), ii.get("mx_peak_gb"), ii.get("rss_peak_gb"),
           ii.get("n_rows"), len(ii.get("failures", []))))
    a("")
    a("## TRAIN quality (loss curve for charts) — fit to training data, NOT test quality")
    try:
        recs = read_jsonl(PROGRESS)
        pts = [(r.get("iteration"), r.get("train_loss"), r.get("active_memory_gb"))
               for r in recs if r.get("event") == "train"]
        a("- (iteration, train_loss, active_memory_gb) points: " + json.dumps(pts))
    except Exception as exc:
        a("- progress points unavailable: %r" % exc)
    a("- Full curve: results/labelled_benchmark/progress.jsonl (chart source). Low train loss only shows fit to the 75 training rows; the held-out scores below are the real quality.")
    a("")
    a("## Test quality BEFORE vs AFTER (primary: joint_exact = edges_multiset AND deadlines_exact)")
    a("| Phase | valid | edges_multiset | deadlines_exact | joint_exact | pair_success base-road | pair_success base-deadline | triplet_all_correct |")
    a("|---|---|---|---|---|---|---|---|")
    for phase, d in info.get("scores", {}).items():
        r = d["report"]
        ov, p = r["overall"], r["paired"]
        a("| %s | %d/%d | %d/%d | %d/%d | %d/%d | %d/%d | %d/%d | %d/%d |" %
          (phase, ov["valid"]["correct"], ov["valid"]["total"],
           ov["edges_multiset"]["correct"], ov["edges_multiset"]["total"],
           ov["deadlines_exact"]["correct"], ov["deadlines_exact"]["total"],
           ov["joint_exact"]["correct"], ov["joint_exact"]["total"],
           p["pair_success_base_road"]["correct"], p["pair_success_base_road"]["total"],
           p["pair_success_base_deadline"]["correct"], p["pair_success_base_deadline"]["total"],
           p["triplet_all_correct"]["correct"], p["triplet_all_correct"]["total"]))
    a("")
    a("## Per-variant joint_exact")
    for phase, d in info.get("scores", {}).items():
        bv = d["report"]["by_variant"]
        a("- %s: %s" % (phase, json.dumps({k: "%d/%d" % (v["joint_exact"]["correct"], v["joint_exact"]["total"]) for k, v in bv.items()}, sort_keys=True)))
    a("")
    a("## Model answer counts / validity / closure IDs on positives")
    for phase, s in info.get("structured", {}).items():
        a("- %s: rows=%d, answers_produced=%d, valid_json=%d, suspected_truncated=%d, closure_positives=%d, closure_multiset_exact=%d, deadline_positives=%d, deadline_exact=%d" %
          (phase, s["n"], s["answers_produced"], s["valid_json"], s["suspected_truncated"],
           s["closure_positive"], s["closure_multiset_exact"], s["deadline_positive"], s["deadline_exact"]))
    a("- Per-row gold vs predicted closed-edge IDs and deadline IDs: results/labelled_benchmark/<phase>_structured.jsonl.")
    a("")
    a("## Routing on the true graph vs VALID model edits")
    for phase, r in info.get("routing", {}).items():
        b = r.get("baseline_no_edits_under_true_graph")
        m = r.get("valid_model_edits_under_true_graph")
        a("- %s: valid_edits=%d, invalid_excluded=%d; baseline feasible=%s/%s served=%s/%s missed=%s unserved=%s | model feasible=%s/%s served=%s/%s missed=%s unserved=%s" %
          (phase, r.get("valid_predictions_used", 0), r.get("invalid_predictions_excluded", 0),
           b and b["feasible"], b and b["n_rows"], b and b["orders_served"], b and b["orders_total"],
           b and b["missed_windows"], b and b["unserved_orders"],
           m and m["feasible"], m and m["n_rows"], m and m["orders_served"], m and m["orders_total"],
           m and m["missed_windows"], m and m["unserved_orders"]))
        if r.get("note"):
            a("  - note: " + r["note"])
    a("- Compact per-row routing records: results/labelled_benchmark/<phase>_routing_aggregate.json; raw: <phase>_routing.json.")
    a("")
    a("## Artifacts")
    a("- results/labelled_benchmark/: run_log.txt, progress.jsonl, summary_counts.json, reproducibility.md, sft_train/train.jsonl, adapters/fresh_sft.safetensors, and per phase: <phase>_raw.jsonl, <phase>_infer_info.json, <phase>_score.json, <phase>_details.jsonl, <phase>_score_stdout.json, <phase>_structured.jsonl, <phase>_valid_preds.jsonl, <phase>_routing.json, <phase>_routing_aggregate.json.")
    a("")
    a("## Known conditions / notes")
    a("- Generate-only evaluation: T=0, max_tokens=256. Truncated or non-JSON outputs are counted invalid, never repaired or invented.")
    a("- Hidden `scenario` was used only by routing.py as ground truth; it was never sent to the model. Model input = instruction text + image pixels only.")
    a("- No tuning on held-out data; no cloud/paid jobs; V1 results (results/baseline, results/qlora) untouched; no source/data edits; no queue edits; no nested agents.")
    a("- Result saved even if poor; invalid outputs never counted correct.")
    if errors:
        a("- ERRORS: " + "; ".join(errors))
    else:
        a("- Errors: none recorded.")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")


def cmd_all():
    OUT.mkdir(parents=True, exist_ok=True)
    info = {}
    errors = []
    try:
        ev = ev_module()
        info["export"] = stage_export()
        # BEFORE: frozen model, no adapter
        info["phases"] = {}
        info["phases"]["baseline_synthetic"] = stage_infer("baseline_synthetic", SYN, "test", "none", "baseline_synthetic")
        info["phases"]["baseline_osm"] = stage_infer("baseline_osm", OSM, "test", "none", "baseline_osm")
        # Fresh local QLoRA from 75 synthetic train rows only
        info["train"] = stage_train()
        # AFTER: same prompt/decode, fresh adapter
        info["phases"]["after_synthetic"] = stage_infer("after_synthetic", SYN, "test", str(ADAPTER), "after_synthetic")
        info["phases"]["after_osm"] = stage_infer("after_osm", OSM, "test", str(ADAPTER), "after_osm")
        info["phases"]["train_diagnostic"] = stage_infer("train_diagnostic", SYN, "train", str(ADAPTER), "train_diagnostic")
        phases = [("baseline_synthetic", SYN), ("baseline_osm", OSM),
                  ("after_synthetic", SYN), ("after_osm", OSM), ("train_diagnostic", SYN)]
        info["scores"] = {}
        info["structured"] = {}
        for phase, gold in phases:
            info["scores"][phase] = stage_score(phase, gold, phase)
            st = stage_structured(phase, gold, phase, ev)
            info["structured"][phase] = {
                "n": len(st), "valid_json": sum(1 for x in st if x["valid_json"]),
                "answers_produced": sum(1 for x in st if x["answer_produced"]),
                "closure_positive": sum(1 for x in st if x["is_closure_positive"]),
                "closure_multiset_exact": sum(1 for x in st if x["is_closure_positive"] and x["closure_multiset_exact"]),
                "deadline_positive": sum(1 for x in st if x["is_deadline_positive"]),
                "deadline_exact": sum(1 for x in st if x["is_deadline_positive"] and x["deadline_exact"]),
                "suspected_truncated": sum(1 for x in st if x["suspected_truncated"]),
            }
        info["routing"] = {}
        for phase, gold in phases[:4]:
            info["routing"][phase] = stage_routing(phase, gold, phase, ev)
    except Exception as exc:
        msg = "%s: %s" % (type(exc).__name__, exc)
        errors.append(msg)
        log("ERROR " + msg)
    finally:
        flush_log()
        info["errors"] = errors
        write_json(SUMMARY, summarize(info))
        write_report(info, errors)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("infer")
    p.add_argument("--phase", required=True)
    p.add_argument("--gold", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--info", required=True)
    p.add_argument("--adapter", default="none")
    p.set_defaults(func=cmd_infer)
    p = sub.add_parser("all")
    p.set_defaults(func=lambda a: cmd_all())
    args = ap.parse_args()
    if not hasattr(args, "func"):
        ap.print_help()
        return 2
    return args.func(args) or 0


if __name__ == "__main__":
    sys.exit(main())
