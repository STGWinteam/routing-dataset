#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tightly bounded local QLoRA pilot for the map/route contest task.

Stages (sequential, each logged):
  1. export-sft : write verified mlx-vlm SFT rows from data/demo/dataset.jsonl split=train
  2. train      : 20-iteration LoRA SFT on the cached 4-bit Qwen3-VL-2B, capped at
                  25 iters / 12 minutes / 20 GB MLX active memory
  3. predict    : re-run the SAME six test rows used by results/baseline with the
                  trained adapter applied, identical prompt and decode settings
  4. score      : score with the same evaluate.py command as the baseline
  5. report     : write reproducibility record with exact numbers, time and memory

No project source is modified. No network/cloud: HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1.
"""
from __future__ import annotations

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
GOLD = ROOT / "data" / "demo" / "dataset.jsonl"
OUT = ROOT / "results" / "qlora"
SFT_DIR = OUT / "sft_train"
ADAPTER_DIR = OUT / "adapters"
ADAPTER = ADAPTER_DIR / "sft.safetensors"
PROGRESS = OUT / "progress.jsonl"
LOG = OUT / "run_log.txt"
PRED = OUT / "predictions_adapter.jsonl"
SCORE = OUT / "score.json"
DETAILS = OUT / "details.jsonl"
SCORE_STDOUT = OUT / "score_stdout.json"
REPORT = OUT / "reproducibility.md"

MODEL = "mlx-community/Qwen3-VL-2B-Instruct-4bit"
ITERS = 20
MAX_TOKENS = 256
TEMPERATURE = 0.0

ENV = os.environ.copy()
ENV["HF_HUB_OFFLINE"] = "1"
ENV["TRANSFORMERS_OFFLINE"] = "1"

_log_lines = []


def log(msg: str) -> None:
    line = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " " + msg
    _log_lines.append(line)
    print(line, flush=True)


def run(cmd, label):
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(ROOT), env=ENV, capture_output=True, text=True)
    dt = time.time() - t0
    log("%s: exit=%d wall=%.3fs cmd=%s" % (label, proc.returncode, dt, shlex.join(cmd)))
    if proc.stdout.strip():
        log("%s stdout (last 4000): %s" % (label, proc.stdout.strip()[-4000:]))
    if proc.stderr.strip():
        log("%s stderr (last 4000): %s" % (label, proc.stderr.strip()[-4000:]))
    return proc, dt


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def stage_export():
    log("STAGE export-sft START")
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = [PY, str(EVAL), "export-sft", "--gold", str(GOLD),
           "--out-dir", str(SFT_DIR), "--split", "train"]
    proc, dt = run(cmd, "export-sft")
    train_file = SFT_DIR / "train.jsonl"
    n = len(read_jsonl(train_file)) if train_file.exists() else 0
    log("STAGE export-sft END rows=%d exit=%d wall=%.3fs" % (n, proc.returncode, dt))
    if proc.returncode != 0 or n != 24:
        raise RuntimeError("export-sft failed or wrong row count (got %d, expected 24)" % n)
    return {"exit": proc.returncode, "wall": dt, "rows": n, "cmd": cmd}


def stage_train():
    log("STAGE train START")
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [PY, "-m", "mlx_vlm.train",
           "--task", "vlm", "--algorithm", "sft",
           "--model", MODEL, "--data", str(SFT_DIR), "--train-split", "train",
           "--train-on-completions",
           "--batch-size", "1", "--gradient-accumulation-steps", "1",
           "--iters", str(ITERS),
           "--learning-rate", "1e-4", "--warmup-steps", "2",
           "--lora-rank", "8", "--lora-alpha", "16",
           "--steps-per-report", "5", "--steps-per-eval", "1000",
           "--steps-per-save", str(ITERS),
           "--max-iters", "25", "--max-minutes", "12", "--max-memory-gb", "20",
           "--progress-file", str(PROGRESS), "--adapter-file", str(ADAPTER)]
    proc, dt = run(cmd, "train")
    exists = ADAPTER.exists() and ADAPTER.stat().st_size > 0
    size = ADAPTER.stat().st_size if exists else 0
    log("STAGE train END exit=%d wall=%.3fs adapter_bytes=%d" % (proc.returncode, dt, size))
    if proc.returncode != 0 or not exists:
        raise RuntimeError("training failed (exit=%d, adapter_present=%s)" % (proc.returncode, exists))
    return {"exit": proc.returncode, "wall": dt, "adapter_bytes": size, "cmd": cmd}


def stage_predict():
    log("STAGE predict-with-adapter START")
    import mlx.core as mx
    import mlx_vlm
    from mlx_vlm import load, generate as mlx_generate
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config

    rows = [r for r in read_jsonl(GOLD) if r.get("split") == "test"]
    log("test rows: %d ids=%s" % (len(rows), [r["id"] for r in rows]))
    t0 = time.time()
    model, processor = load(MODEL, adapter_path=str(ADAPTER))
    config = load_config(MODEL)
    preds = []
    for row in rows:
        img = (GOLD.parent / str(row["image"])).resolve()
        if not img.is_file():
            log("WARNING missing image for %s: %s" % (row["id"], img))
            prediction = ""
        else:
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
                log("WARNING generation failed for %s: %r" % (row["id"], exc))
                prediction = ""
        preds.append({"id": row["id"], "prediction": prediction})
        log("  predicted %s len=%d" % (row["id"], len(prediction)))
    dt = time.time() - t0
    PRED.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in preds) + "\n", encoding="utf-8")
    peak_mx = mx.get_peak_memory() / 1e9
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    log("STAGE predict-with-adapter END wall=%.3fs mx_peak_gb=%.3f rss_peak_gb=%.3f mlx_vlm=%s" %
        (dt, peak_mx, peak_rss, getattr(mlx_vlm, "__version__", "?")))
    return {"wall": dt, "mx_peak_gb": round(peak_mx, 3), "rss_peak_gb": round(peak_rss, 3),
            "n": len(preds)}


def stage_score():
    log("STAGE score START")
    cmd = [PY, str(EVAL), "score", "--gold", str(GOLD), "--pred", str(PRED),
           "--split", "test", "--out", str(SCORE), "--details-out", str(DETAILS)]
    proc, dt = run(cmd, "score")
    if SCORE.exists():
        SCORE_STDOUT.write_text(proc.stdout, encoding="utf-8")
    log("STAGE score END exit=%d wall=%.3fs" % (proc.returncode, dt))
    if proc.returncode != 0:
        raise RuntimeError("score failed")
    return {"wall": dt, "cmd": cmd, "report": json.loads(SCORE.read_text(encoding="utf-8"))}


def structured_answers():
    spec = importlib.util.spec_from_file_location("evaluate_mod", str(EVAL))
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    out = []
    for pr in read_jsonl(PRED):
        raw = pr.get("prediction")
        target, status = ev.parse_prediction(raw, strict=False)
        out.append({"id": pr.get("id"), "status": status,
                    "parsed": target.to_dict() if target is not None else None,
                    "raw_preview": (raw[:300] if isinstance(raw, str) else raw)})
    (OUT / "structured_answers.jsonl").write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in out) + "\n", encoding="utf-8")
    return out


def make_report(info, report, structured, error):
    lines = ["# Local QLoRA pilot reproducibility record", ""]
    lines.append("- Generated (UTC): " + time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    lines.append("- Python: " + sys.version.split()[0] + " (" + sys.executable + ")")
    lines.append("- Model: %s (cached 4-bit weights; HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1)" % MODEL)
    lines.append("- Gold: data/demo/dataset.jsonl split=train for SFT (24 rows, districts 01-08); "
                 "split=test for evaluation (6 rows, districts 11-12). Test rows were NEVER used in training; "
                 "no validation was optimised on.")
    lines.append("")
    lines.append("## Commands")
    for k in ("export", "train", "score"):
        if k in info and "cmd" in info[k]:
            lines.append("- %s: `%s`" % (k, shlex.join(info[k]["cmd"])))
    lines.append("- predict adapter: mlx_vlm.load(MODEL, adapter_path=ADAPTER); "
                 "apply_chat_template(processor, config, prompt, num_images=1); "
                 "generate(max_tokens=%d, temperature=%s, verbose=False) -- identical prompt/decode to baseline"
                 % (MAX_TOKENS, TEMPERATURE))
    lines.append("")
    lines.append("## Wall time and memory")
    for k in ("export", "train", "predict", "score"):
        if k in info and "wall" in info[k]:
            lines.append("- %s wall: %.3f s" % (k, info[k]["wall"]))
    if "train" in info:
        lines.append("- train adapter bytes: %d" % info["train"]["adapter_bytes"])
    if "predict" in info:
        lines.append("- inference MLX peak memory: %.3f GB; process peak RSS: %.3f GB"
                     % (info["predict"]["mx_peak_gb"], info["predict"]["rss_peak_gb"]))
    prog = OUT / "progress.jsonl"
    if prog.exists():
        recs = read_jsonl(prog)
        mems = [r.get("active_memory_gb") for r in recs if r.get("event") == "train" and r.get("active_memory_gb") is not None]
        if mems:
            lines.append("- train active MLX memory per report (GB): %s; max %.3f GB" % (mems, max(mems)))
    lines.append("")
    if error:
        lines.append("## BLOCKED / ERROR")
        lines.append("- " + str(error))
        lines.append("")
    if report is not None:
        lines.append("## Adapter accuracy on the same six test rows (primary metric: joint_exact)")
        ov = report["overall"]
        for m in ("valid", "edges_ordered", "edges_multiset", "deadlines_exact", "joint_exact", "joint_strict"):
            d = ov[m]
            lines.append("- %s: %d/%d (rate %s)" % (m, d["correct"], d["total"], d["rate"]))
        lines.append("- status_breakdown: " + json.dumps(report["counts"]["status_breakdown"], ensure_ascii=False))
        p = report["paired"]
        lines.append("- pair_success_base_road: " + json.dumps(p["pair_success_base_road"], ensure_ascii=False))
        lines.append("- pair_success_base_deadline: " + json.dumps(p["pair_success_base_deadline"], ensure_ascii=False))
        lines.append("- triplet_all_correct: " + json.dumps(p["triplet_all_correct"], ensure_ascii=False))
        lines.append("")
        lines.append("## Baseline (frozen model, results/baseline/score.json) for comparison")
        try:
            base = json.loads((ROOT / "results" / "baseline" / "score.json").read_text(encoding="utf-8"))
            b = base["paired"]
            lines.append("- baseline joint_exact: %d/%d; pair_success_base_road=%s; pair_success_base_deadline=%s"
                         % (base["overall"]["joint_exact"]["correct"], base["overall"]["joint_exact"]["total"],
                            json.dumps(b["pair_success_base_road"], ensure_ascii=False),
                            json.dumps(b["pair_success_base_deadline"], ensure_ascii=False)))
        except Exception as exc:
            lines.append("- baseline comparison unavailable: %r" % exc)
        lines.append("")
        lines.append("## Per-row status")
        for s in structured:
            lines.append("- id=%s status=%s" % (s["id"], s["status"]))
    lines.append("")
    lines.append("## Notes")
    lines.append("- No project source edits; model weights stay in cache; no cloud/paid jobs; no nested agents; no queue edits.")
    lines.append("- Exact results reported even if zero. Invalid/truncated outputs are never counted correct.")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    info, report, structured, error = {}, None, [], None
    try:
        info["export"] = stage_export()
        info["train"] = stage_train()
        info["predict"] = stage_predict()
        s = stage_score()
        info["score"] = {"wall": s["wall"], "cmd": s["cmd"]}
        report = s["report"]
        structured = structured_answers()
    except Exception as exc:
        error = "%s: %s" % (type(exc).__name__, exc)
        log("ERROR " + error)
    finally:
        LOG.write_text("\n".join(_log_lines) + "\n", encoding="utf-8")
        make_report(info, report, structured, error)
    print("QLORA_PILOT_DONE error=%r" % error)
    return 0 if error is None else 1


if __name__ == "__main__":
    sys.exit(main())
