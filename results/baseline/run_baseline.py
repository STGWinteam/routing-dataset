#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local baseline: run evaluate.py predict on demo test split, score, and record artifacts."""
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(".")
PY = "python3"
EVAL = ROOT / "src" / "evaluate.py"
GOLD = ROOT / "data" / "demo" / "dataset.jsonl"
OUT = ROOT / "results" / "baseline"
OUT.mkdir(parents=True, exist_ok=True)

MODEL = "mlx-community/Qwen3-VL-2B-Instruct-4bit"
PRED = OUT / "predictions.jsonl"
REPORT = OUT / "score.json"
DETAILS = OUT / "details.jsonl"
PRED_LOG = OUT / "predict.log"
SCORE_STDOUT = OUT / "score_stdout.json"

env = os.environ.copy()
env["HF_HUB_OFFLINE"] = "1"
env["TRANSFORMERS_OFFLINE"] = "1"

def run(cmd, log_path):
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True)
    dt = time.time() - t0
    log_path.write_text(
        "COMMAND: " + " ".join(cmd) + "\n"
        "EXIT: %d\nWALL_SECONDS: %.3f\n\n--- STDOUT ---\n%s\n--- STDERR ---\n%s\n"
        % (proc.returncode, dt, proc.stdout, proc.stderr),
        encoding="utf-8",
    )
    return proc, dt

predict_cmd = [PY, str(EVAL), "predict", "--gold", str(GOLD), "--out", str(PRED),
               "--model", MODEL, "--split", "test", "--max-tokens", "256", "--temperature", "0.0"]
score_cmd = [PY, str(EVAL), "score", "--gold", str(GOLD), "--pred", str(PRED),
             "--split", "test", "--out", str(REPORT), "--details-out", str(DETAILS)]

proc_p, dt_p = run(predict_cmd, PRED_LOG)
proc_s, dt_s = run(score_cmd, SCORE_STDOUT)

pred_rows = []
if PRED.exists():
    for line in PRED.read_text(encoding="utf-8").splitlines():
        if line.strip():
            pred_rows.append(json.loads(line))
(OUT / "raw_answers.json").write_text(
    json.dumps(pred_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

spec = importlib.util.spec_from_file_location("evaluate_mod", str(EVAL))
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
structured = []
for pr in pred_rows:
    raw = pr.get("prediction")
    target, status = ev.parse_prediction(raw, strict=False)
    entry = {"id": pr.get("id"), "status": status,
             "parsed": target.to_dict() if target is not None else None,
             "raw_preview": (raw[:400] if isinstance(raw, str) else raw)}
    if isinstance(raw, str) and status != "ok":
        s = raw.strip()
        entry["suspected_truncated"] = ("{" in s and s.count("{") > s.count("}"))
    else:
        entry["suspected_truncated"] = False
    structured.append(entry)
(OUT / "structured_answers.jsonl").write_text(
    "\n".join(json.dumps(e, ensure_ascii=False) for e in structured) + "\n", encoding="utf-8")

report = json.loads(REPORT.read_text(encoding="utf-8")) if REPORT.exists() else None

def ver():
    import mlx_vlm, platform
    return {"python": sys.version.split()[0], "platform": platform.platform(),
            "mlx_vlm": getattr(mlx_vlm, "__version__", "?")}

lines = []
lines.append("# Local baseline reproducibility record")
lines.append("")
lines.append("- Generated (UTC): " + time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
lines.append("- Environment: " + json.dumps(ver(), ensure_ascii=False))
lines.append("- Model: %s (cache: ~/.cache/huggingface/hub/models--mlx-community--Qwen3-VL-2B-Instruct-4bit, weights blob 1,782,040,921 bytes)" % MODEL)
lines.append("- Gold: data/demo/dataset.jsonl, split=test (6 rows, 2 pair_ids x 3 variants)")
lines.append("- Offline flags: HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1 (no network/cloud)")
lines.append("")
lines.append("## Commands")
lines.append("- predict: `" + " ".join(predict_cmd) + "`")
lines.append("- score:   `" + " ".join(score_cmd) + "`")
lines.append("")
lines.append("## Runtime")
lines.append("- predict wall: %.3f s (exit %d)" % (dt_p, proc_p.returncode))
lines.append("- score wall:   %.3f s (exit %d)" % (dt_s, proc_s.returncode))
lines.append("")
if report:
    lines.append("## Accuracy (primary metric: joint_exact = edges_multiset AND deadlines_exact)")
    ov = report["overall"]
    for m in ("valid", "edges_ordered", "edges_multiset", "deadlines_exact", "joint_exact", "joint_strict"):
        d = ov[m]
        lines.append("- %s: %d/%d (rate %s)" % (m, d["correct"], d["total"], d["rate"]))
    lines.append("- status_breakdown: " + json.dumps(report["counts"]["status_breakdown"], ensure_ascii=False))
    lines.append("- invalid_or_missing: %d" % report["counts"]["invalid_or_missing"])
    lines.append("")
    lines.append("## By variant (joint_exact)")
    for v, d in report["by_variant"].items():
        lines.append("- %s: %d/%d" % (v, d["joint_exact"]["correct"], d["joint_exact"]["total"]))
    lines.append("")
    lines.append("## Paired (BOTH variants correct on same pair_id)")
    p = report["paired"]
    lines.append("- pair_success_base_road: %s" % json.dumps(p["pair_success_base_road"], ensure_ascii=False))
    lines.append("- pair_success_base_deadline: %s" % json.dumps(p["pair_success_base_deadline"], ensure_ascii=False))
    lines.append("- triplet_all_correct: %s" % json.dumps(p["triplet_all_correct"], ensure_ascii=False))
    lines.append("- warnings: " + json.dumps(p["warnings"], ensure_ascii=False))
lines.append("")
lines.append("## Observed failures / malformed outputs")
fails = [e for e in structured if e["status"] != "ok"]
lines.append("- non-ok predictions: %d of %d" % (len(fails), len(structured)))
for e in fails:
    lines.append("  - id=%s status=%s suspected_truncated=%s raw=%r" %
                 (e["id"], e["status"], e["suspected_truncated"], e["raw_preview"]))
if proc_p.stderr.strip():
    lines.append("- predict stderr: " + proc_p.stderr.strip()[:2000])
lines.append("")
lines.append("## Notes")
lines.append("- Outcome saved even if poor; no predictions invented. Invalid/truncated outputs never counted correct.")
lines.append("- Routing-under-ground-truth example was NOT run here (teammate handles choosing the example).")
lines.append("- No evaluate.py edits; no cloud/paid jobs; no training.")
(OUT / "reproducibility.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

print("DONE predict_exit=%d score_exit=%d predict_wall=%.3f score_wall=%.3f" %
      (proc_p.returncode, proc_s.returncode, dt_p, dt_s))
