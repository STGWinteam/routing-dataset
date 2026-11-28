#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluate.py -- laptop-friendly baseline evaluation for the map/route task.

TESTED in this environment (stdlib only, no network, no model weights):
  * score        : score cached predictions JSONL against gold JSONL
  * selftest     : built-in synthetic smoke check of parser/metrics/pair success
  * export-sft   : write verified mlx-vlm image+messages SFT JSONL (file IO only)
  * status       : print the tested / not-done matrix and machine details

NOT DONE / NOT TESTED in this environment:
  * predict : MLX-VLM 4-bit inference. Neither `mlx` nor `mlx_vlm` is installed
              here and Python is 3.9.6 (mlx-vlm requires 3.10+); no weights are
              present. The code follows the official MLX-VLM Python API but has
              NEVER been executed. Run `status` for details and doc links.
  * MLX-VLM SFT / QLoRA training: only a data export is produced; no training
    was run. The export schema was verified from upstream docs AND loader
    source, not by executing a training job.

PRIMARY METRIC
  Pair success: for one pair_id, BOTH the base and the altered variant are
  correct. Reported as paired.pair_success_base_road / _base_deadline counts
  and rates; the optional triplet requires base + road + deadline all correct.
  Marginal rates and paired deltas are diagnostics only: they cannot replace
  pair success (see the selftest case where they tie but pair success differs).

DATA CONTRACT
  Gold JSONL row: id, district_id, pair_id (same across variants),
    variant in {base,road,deadline}, split in {train,val,test},
    image (relative to the JSONL parent), instruction,
    target = {closed_edges: [string], deadline_updates: {order_id: int minutes
    from midnight}}, scenario (HIDDEN -- never read, never sent to a model).
  Prediction JSONL row: {id, prediction}. `prediction` may be a JSON string,
    a fenced ```json string, a string containing one JSON object, or an object.
  Invalid / missing predictions are counted in the denominator but are NEVER
  counted as correct.

Official docs consulted (upstream README + loader source):
  * MLX-VLM README, "Fine-tuning": https://github.com/Neywa-Labs/mlx-vlm#fine-tuning
  * MLX-VLM training guide, "Row formats": https://github.com/Neywa-Labs/mlx-vlm/blob/main/docs/training.md#row-formats
  * MLX-VLM loader (images/messages): https://github.com/Neywa-Labs/mlx-vlm/blob/main/mlx_vlm/trainer/datasets/next_token.py
  * MLX-VLM inference API: https://github.com/Neywa-Labs/mlx-vlm#python-script
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_MODEL = "mlx-community/Qwen3-VL-2B-Instruct-4bit"
METRICS = (
    "valid",
    "edges_ordered",
    "edges_multiset",
    "deadlines_exact",
    "joint_exact",
    "joint_strict",
)
TARGET_KEYS = {"closed_edges", "deadline_updates"}
SPLIT_TO_FILE = {"train": "train.jsonl", "val": "valid.jsonl", "test": "test.jsonl"}


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------
def read_jsonl(path: str) -> List[Tuple[int, Dict[str, Any]]]:
    p = Path(path)
    out: List[Tuple[int, Dict[str, Any]]] = []
    with p.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError as exc:
                raise ValueError("%s:%d invalid JSON: %s" % (p, lineno, exc))
            if not isinstance(obj, dict):
                raise ValueError("%s:%d expected a JSON object" % (p, lineno))
            out.append((lineno, obj))
    return out


def load_gold(path: str, split: Optional[str] = None) -> List[Dict[str, Any]]:
    required = ("id", "district_id", "pair_id", "variant", "split", "image", "instruction", "target")
    rows: List[Dict[str, Any]] = []
    for lineno, obj in read_jsonl(path):
        missing = [k for k in required if k not in obj]
        if missing:
            raise ValueError("%s:%d missing keys %s" % (path, lineno, missing))
        if split is not None and obj["split"] != split:
            continue
        tgt, _extra = normalize_target(obj["target"], strict=False)
        if tgt is None:
            raise ValueError("%s:%d invalid target for id=%r" % (path, lineno, obj["id"]))
        row = dict(obj)
        row["id_key"] = str(obj["id"])
        row["target_obj"] = tgt
        # `scenario` is deliberately left in `row` but is never used downstream.
        rows.append(row)
    return rows


def load_predictions(path: str) -> Tuple[Dict[str, Any], List[str]]:
    out: Dict[str, Any] = {}
    warnings: List[str] = []
    for lineno, obj in read_jsonl(path):
        if "id" not in obj or "prediction" not in obj:
            raise ValueError("%s:%d prediction row needs id and prediction" % (path, lineno))
        key = str(obj["id"])
        if key in out:
            warnings.append("duplicate prediction id %r at line %d (kept first)" % (key, lineno))
            continue
        out[key] = obj["prediction"]
    return out, warnings


# ---------------------------------------------------------------------------
# Normalization and parsing
# ---------------------------------------------------------------------------
def clean_edges(value: Any) -> Optional[List[str]]:
    if not isinstance(value, list):
        return None
    out: List[str] = []
    for edge in value:
        if not isinstance(edge, str):
            return None
        edge = edge.strip()
        if not edge:
            return None
        out.append(edge)
    return out


def clean_deadlines(value: Any) -> Optional[Dict[str, int]]:
    if not isinstance(value, dict):
        return None
    out: Dict[str, int] = {}
    for key, val in value.items():
        k = str(key).strip()
        if not k or isinstance(val, bool) or not isinstance(val, int):
            return None
        out[k] = val
    return out


class Target(object):
    __slots__ = ("edges", "edge_counter", "deadlines")

    def __init__(self, edges: List[str], deadlines: Dict[str, int]) -> None:
        self.edges = tuple(edges)
        self.edge_counter = collections.Counter(self.edges)
        self.deadlines = deadlines

    def to_dict(self) -> Dict[str, Any]:
        return {
            "closed_edges": list(self.edges),
            "deadline_updates": dict(self.deadlines),
        }


def normalize_target(value: Any, strict: bool = False) -> Tuple[Optional[Target], set]:
    if not isinstance(value, dict):
        return None, set()
    extra = set(value.keys()) - TARGET_KEYS
    if strict and extra:
        return None, extra
    edges = clean_edges(value.get("closed_edges"))
    deadlines = clean_deadlines(value.get("deadline_updates"))
    if edges is None or deadlines is None:
        return None, extra
    return Target(edges, deadlines), extra


def _strip_fence(text: str) -> Optional[str]:
    m = re.match(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", text, re.S | re.I)
    return m.group(1) if m else None


def _first_json_object(text: str) -> Optional[str]:
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def parse_prediction(raw: Any, strict: bool = False) -> Tuple[Optional[Target], str]:
    """Return (target_or_None, status). Status is never 'ok' for bad output."""
    if raw is None:
        return None, "missing"
    obj: Any = None
    if isinstance(raw, dict):
        obj = raw
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None, "empty"
        candidates: List[str] = [text]
        fenced = _strip_fence(text)
        if fenced:
            candidates.append(fenced.strip())
        embedded = _first_json_object(text)
        if embedded:
            candidates.append(embedded)
        for candidate in candidates:
            try:
                parsed = json.loads(candidate)
                obj = parsed
                break
            except (json.JSONDecodeError, ValueError):
                continue
        if obj is None:
            return None, "parse_error"
    else:
        return None, "schema_error"
    if not isinstance(obj, dict):
        return None, "schema_error"
    target, extra = normalize_target(obj, strict=strict)
    if target is None:
        if strict and extra and "closed_edges" in obj and "deadline_updates" in obj:
            return None, "extra_keys"
        return None, "schema_error"
    return target, "ok"


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def score_one(gold: Target, pred: Optional[Target], valid: bool) -> Dict[str, bool]:
    met = {m: False for m in METRICS}
    if not valid or pred is None:
        return met
    met["valid"] = True
    met["edges_ordered"] = pred.edges == gold.edges
    met["edges_multiset"] = pred.edge_counter == gold.edge_counter
    met["deadlines_exact"] = pred.deadlines == gold.deadlines
    met["joint_exact"] = met["edges_multiset"] and met["deadlines_exact"]
    met["joint_strict"] = met["edges_ordered"] and met["deadlines_exact"]
    return met


def aggregate(items: List[Dict[str, bool]]) -> Dict[str, Dict[str, Any]]:
    n = len(items)
    out: Dict[str, Dict[str, Any]] = {}
    for m in METRICS:
        c = sum(1 for x in items if x[m])
        out[m] = {"correct": c, "total": n, "rate": round(c / n, 6) if n else None}
    return out


def _mean(values: List[float]) -> Optional[float]:
    return round(sum(values) / len(values), 6) if values else None


def _rate(correct: int, total: int) -> Dict[str, Any]:
    return {"correct": correct, "total": total,
            "rate": round(correct / total, 6) if total else None}


def paired_metrics(scored: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_pair: Dict[str, Dict[str, Dict[str, bool]]] = collections.defaultdict(dict)
    warnings: List[str] = []
    for entry in scored:
        pid = str(entry["row"]["pair_id"])
        variant = str(entry["row"]["variant"])
        if variant in by_pair[pid]:
            warnings.append("duplicate pair_id=%r variant=%r (kept first)" % (pid, variant))
        else:
            by_pair[pid][variant] = entry["metrics"]

    def block(a: str, b: str) -> Dict[str, Any]:
        pairs = [(d[a], d[b]) for d in by_pair.values() if a in d and b in d]
        if not pairs:
            return {"n_pairs": 0, "base_rate": None, "other_rate": None,
                    "mean_delta_joint_exact": None, "improved": 0, "regressed": 0,
                    "unchanged": 0, "pair_success": _rate(0, 0)}
        base_rate = _mean([float(x["joint_exact"]) for x, _ in pairs])
        other_rate = _mean([float(y["joint_exact"]) for _, y in pairs])
        deltas = [int(y["joint_exact"]) - int(x["joint_exact"]) for x, y in pairs]
        both = sum(1 for x, y in pairs if x["joint_exact"] and y["joint_exact"])
        return {
            "n_pairs": len(pairs),
            "base_rate": base_rate,
            "other_rate": other_rate,
            "mean_delta_joint_exact": _mean([float(d) for d in deltas]),
            "improved": sum(1 for d in deltas if d > 0),
            "regressed": sum(1 for d in deltas if d < 0),
            "unchanged": sum(1 for d in deltas if d == 0),
            # PRIMARY: BOTH variants correct on the SAME pair_id.
            "pair_success": _rate(both, len(pairs)),
        }

    br = block("base", "road")
    bd = block("base", "deadline")
    triplets = [d for d in by_pair.values()
                if all(v in d for v in ("base", "road", "deadline"))]
    all_three = sum(1 for d in triplets
                    if d["base"]["joint_exact"] and d["road"]["joint_exact"]
                    and d["deadline"]["joint_exact"])
    return {
        "n_pairs_total": len(by_pair),
        # PRIMARY METRICS
        "pair_success_base_road": br["pair_success"],
        "pair_success_base_deadline": bd["pair_success"],
        "triplet_all_correct": _rate(all_three, len(triplets)),
        # Diagnostic / support metrics
        "base_vs_road": br,
        "base_vs_deadline": bd,
        "warnings": warnings,
    }


def score_rows(gold_rows: List[Dict[str, Any]], preds: Dict[str, Any],
               strict: bool = False, split: Optional[str] = None) -> Dict[str, Any]:
    scored: List[Dict[str, Any]] = []
    status_counter: collections.Counter = collections.Counter()
    for row in gold_rows:
        if split is not None and row.get("split") != split:
            continue
        key = row["id_key"]
        if key not in preds:
            target, status = None, "missing"
        else:
            target, status = parse_prediction(preds[key], strict=strict)
        status_counter[status] += 1
        scored.append({
            "row": row,
            "status": status,
            "metrics": score_one(row["target_obj"], target, status == "ok"),
        })

    by_variant: Dict[str, List[Dict[str, bool]]] = collections.defaultdict(list)
    by_split: Dict[str, List[Dict[str, bool]]] = collections.defaultdict(list)
    for entry in scored:
        by_variant[str(entry["row"]["variant"])].append(entry["metrics"])
        by_split[str(entry["row"]["split"])].append(entry["metrics"])

    report = {
        "primary_metric": "paired.pair_success_base_road / paired.pair_success_base_deadline",
        "primary_metric_definition": "both base and altered variants correct on the same pair_id",
        "optional_metric": "paired.triplet_all_correct (base + road + deadline all correct)",
        "config": {"strict_schema": strict, "split_filter": split},
        "counts": {
            "gold_rows": len(scored),
            "predictions_supplied": len(preds),
            "status_breakdown": dict(status_counter),
            "invalid_or_missing": sum(v for k, v in status_counter.items() if k != "ok"),
        },
        "overall": aggregate([e["metrics"] for e in scored]),
        "by_variant": {k: aggregate(v) for k, v in sorted(by_variant.items())},
        "by_split": {k: aggregate(v) for k, v in sorted(by_split.items())},
        "paired": paired_metrics(scored),
        "warnings": [],
    }
    return report


def detail_lines(report: Dict[str, Any], scored: List[Dict[str, Any]]) -> List[str]:
    lines = []
    for entry in scored:
        rec = {
            "id": entry["row"]["id"],
            "pair_id": entry["row"]["pair_id"],
            "variant": entry["row"]["variant"],
            "split": entry["row"]["split"],
            "status": entry["status"],
        }
        rec.update(entry["metrics"])
        lines.append(json.dumps(rec, ensure_ascii=False, sort_keys=True))
    return lines


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def cmd_score(args: argparse.Namespace) -> int:
    gold = load_gold(args.gold, split=args.split)
    preds, warnings = load_predictions(args.pred)
    report = score_rows(gold, preds, strict=args.strict_schema, split=None)
    report["warnings"].extend(warnings)
    payload = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    print(payload)
    if args.out:
        Path(args.out).write_text(payload + "\n", encoding="utf-8")
    if args.details_out:
        scored = []
        for row in gold:
            key = row["id_key"]
            target, status = (None, "missing") if key not in preds else parse_prediction(preds[key], strict=args.strict_schema)
            scored.append({"row": row, "status": status, "metrics": score_one(row["target_obj"], target, status == "ok")})
        Path(args.details_out).write_text("\n".join(detail_lines(report, scored)) + "\n", encoding="utf-8")
    return 0


def cmd_export_sft(args: argparse.Namespace) -> int:
    """Export upstream-verified mlx-vlm SFT rows: {images: [...], messages: [...]}."""
    rows = load_gold(args.gold, split=args.split)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_parent = Path(args.gold).resolve().parent
    buckets: Dict[str, List[str]] = collections.defaultdict(list)

    def image_path(row: Dict[str, Any]) -> str:
        rel = Path(str(row["image"]))
        cand = Path(args.image_root) / rel if args.image_root else jsonl_parent / rel
        cand = cand.resolve()
        if not cand.is_file():
            raise ValueError("missing image for id=%s: %s (refusing to export a row "
                             "without its map)" % (row["id"], cand))
        return str(cand)

    for row in rows:
        target: Target = row["target_obj"]
        messages: List[Dict[str, str]] = []
        if args.system:
            messages.append({"role": "system", "content": args.system})
        messages.append({"role": "user", "content": str(row["instruction"])})
        messages.append({
            "role": "assistant",
            "content": json.dumps(target.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        })
        record = {"images": [image_path(row)], "messages": messages}
        fname = SPLIT_TO_FILE.get(str(row["split"]), str(row["split"]) + ".jsonl")
        buckets[fname].append(json.dumps(record, ensure_ascii=False))

    for fname, lines in sorted(buckets.items()):
        (out_dir / fname).write_text("\n".join(lines) + "\n", encoding="utf-8")
    readme = (
        "mlx-vlm VLM SFT export -- STATUS: NOT TESTED (no training was run).\n"
        "Each row is the upstream-verified schema:\n"
        "  {\"images\": [\"/abs/path/map.png\"], \"messages\": [{\"role\":\"user\",...},{\"role\":\"assistant\",...}]}\n"
        "Verified in upstream README + docs/training.md 'Row formats' AND in the loader\n"
        "  VisionDataset.process (which reads images/messages directly):\n"
        "  https://github.com/Neywa-Labs/mlx-vlm/blob/main/docs/training.md#row-formats\n"
        "  https://github.com/Neywa-Labs/mlx-vlm/blob/main/mlx_vlm/trainer/datasets/next_token.py\n"
        "Splits: train.jsonl, valid.jsonl, test.jsonl (mlx-vlm also accepts validation.jsonl).\n"
        "Image paths are ABSOLUTE (no image copying, no silent dropping); a missing\n"
        "image is a hard error. The hidden `scenario` field is never exported.\n\n"
        "Train command example (4-bit base already quantized => QLoRA-style):\n"
        "  python -m mlx_vlm.train --model mlx-community/Qwen3-VL-2B-Instruct-4bit --data <this-dir> --algorithm sft --train-on-completions --batch-size 1 --gradient-accumulation-steps 4 --iters 100 --max-minutes 30 --max-memory-gb 20 --adapter-file adapters/sft/weights.safetensors\n"
        "Install: pip install -U 'mlx-vlm[train]' (Python 3.10+).\n"
        "NOT TESTED here: no training/inference ran, no weights downloaded.\n"
    )
    (out_dir / "README.txt").write_text(readme, encoding="utf-8")
    sys.stderr.write(readme)
    sys.stderr.write("Wrote %d file(s) to %s\n" % (len(buckets) + 1, out_dir))
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    rows = load_gold(args.gold, split=args.split)
    if args.limit is not None:
        rows = rows[:args.limit]
    jsonl_parent = Path(args.gold).resolve().parent

    def image_path(row: Dict[str, Any]) -> Optional[str]:
        rel = Path(str(row["image"]))
        cand = Path(args.image_root) / rel if args.image_root else jsonl_parent / rel
        cand = cand.resolve()
        if not cand.is_file():
            sys.stderr.write("WARNING missing image for id=%s: %s\n" % (row["id"], cand))
            return None
        return str(cand)

    planned = [(r, image_path(r)) for r in rows]
    if args.dry_run:
        sys.stderr.write("DRY RUN: %d rows, model=%s, no MLX import, no writes.\n" % (len(planned), args.model))
        for r, img in planned[:3]:
            sys.stderr.write("  id=%s variant=%s image=%s\n" % (r["id"], r["variant"], img))
        return 0

    try:
        from mlx_vlm import load, generate as mlx_generate
        from mlx_vlm.prompt_utils import apply_chat_template
        from mlx_vlm.utils import load_config
    except Exception as exc:
        raise SystemExit("mlx_vlm is not available (%s). Install on Apple Silicon with "
                         "`pip install -U mlx-vlm` (Python 3.10+). Use `score` for cached "
                         "predictions without MLX." % exc)

    load_kwargs: Dict[str, Any] = {}
    if args.trust_remote_code:
        load_kwargs["processor_config"] = {"trust_remote_code": True}
    try:
        model, processor = load(args.model, **load_kwargs)
    except TypeError:
        model, processor = load(args.model)
    config = load_config(args.model)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row, img in planned:
            prompt = str(row["instruction"])
            if args.schema_hint:
                prompt = prompt + "\n" + args.schema_hint
            images = [img] if img else []
            try:
                formatted = apply_chat_template(processor, config, prompt, num_images=len(images))
                result = mlx_generate(model, processor, formatted, images,
                                      max_tokens=args.max_tokens,
                                      temperature=args.temperature, verbose=False)
                text = getattr(result, "text", result)
                if isinstance(text, list):
                    text = text[-1] if text else ""
                prediction = str(text)
            except Exception as exc:
                sys.stderr.write("WARNING generation failed for id=%s: %s\n" % (row["id"], exc))
                prediction = ""
            fh.write(json.dumps({"id": row["id"], "prediction": prediction}, ensure_ascii=False) + "\n")
            fh.flush()
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    import importlib.util
    import platform
    print(json.dumps({
        "tested": [
            "score: stdlib-only scoring of cached predictions JSONL; PRIMARY = pair success",
            "selftest: synthetic check incl. case where marginals/delta tie but pair success differs",
            "export-sft: verified mlx-vlm image+messages JSONL file writing (no training)",
            "predict --dry-run: prompt/image planning without MLX or writes",
        ],
        "not_done_or_not_tested": [
            "predict (actual inference): mlx/mlx_vlm absent; system Python 3.9.6 while "
            "mlx-vlm requires 3.10+; no weights downloaded",
            "MLX-VLM SFT/QLoRA training: no training run performed; data export only",
            "No cloud / paid jobs and no large model downloads were performed here",
        ],
        "environment": {
            "machine": platform.machine(),
            "os": platform.platform(),
            "python": sys.version.split()[0],
            "python_path": sys.executable,
            "has_mlx": importlib.util.find_spec("mlx") is not None,
            "has_mlx_vlm": importlib.util.find_spec("mlx_vlm") is not None,
        },
        "official_docs": [
            "https://github.com/Neywa-Labs/mlx-vlm#fine-tuning",
            "https://github.com/Neywa-Labs/mlx-vlm/blob/main/docs/training.md#row-formats",
            "https://github.com/Neywa-Labs/mlx-vlm/blob/main/mlx_vlm/trainer/datasets/next_token.py",
            "https://github.com/Neywa-Labs/mlx-vlm#python-script",
        ],
        "default_model": DEFAULT_MODEL,
    }, ensure_ascii=False, indent=2))
    return 0


def cmd_selftest(args: argparse.Namespace) -> int:
    def mk(i, pair, variant, ce, du, split="val"):
        target, _ = normalize_target({"closed_edges": ce, "deadline_updates": du})
        return {
            "id": i, "id_key": str(i), "district_id": "d1", "pair_id": pair,
            "variant": variant, "split": split, "image": "x.png",
            "instruction": "solve", "target_obj": target,
        }

    rows = [
        mk("a", "p1", "base", ["A-B", "C-D"], {"7": 540}),
        mk("b", "p1", "road", ["A-B", "C-D"], {"7": 540}),
        mk("c", "p1", "deadline", ["A-B", "C-D"], {"7": 600}),
        mk("d", "p2", "base", ["X-Y"], {"3": 60}),
    ]
    good = json.dumps({"closed_edges": ["A-B", "C-D"], "deadline_updates": {"7": 540}})
    rep = score_rows(rows, {"a": good, "d": "not json at all"})
    assert rep["counts"]["gold_rows"] == 4
    assert rep["counts"]["status_breakdown"]["missing"] == 2
    assert rep["counts"]["status_breakdown"]["parse_error"] == 1
    assert rep["counts"]["status_breakdown"]["ok"] == 1
    assert rep["overall"]["joint_exact"]["correct"] == 1
    assert rep["overall"]["joint_exact"]["total"] == 4
    assert rep["overall"]["valid"]["correct"] == 1

    fenced = "```json\n" + json.dumps({"closed_edges": ["C-D", "A-B"], "deadline_updates": {"7": 540}}) + "\n```"
    rep2 = score_rows([rows[0]], {"a": fenced})
    assert rep2["overall"]["edges_ordered"]["correct"] == 0
    assert rep2["overall"]["edges_multiset"]["correct"] == 1
    assert rep2["overall"]["joint_exact"]["correct"] == 1
    assert rep2["overall"]["joint_strict"]["correct"] == 0

    extra = json.dumps({"closed_edges": ["A-B", "C-D"], "deadline_updates": {"7": 540}, "note": "hi"})
    assert score_rows([rows[0]], {"a": extra})["overall"]["joint_exact"]["correct"] == 1
    assert score_rows([rows[0]], {"a": extra}, strict=True)["overall"]["joint_exact"]["correct"] == 0

    rep3 = score_rows(rows, {
        "a": good,
        "b": good,
        "c": json.dumps({"closed_edges": ["A-B", "C-D"], "deadline_updates": {"7": 540}}),
    })
    assert rep3["paired"]["base_vs_road"]["n_pairs"] == 1
    assert rep3["paired"]["base_vs_road"]["mean_delta_joint_exact"] == 0.0
    assert rep3["paired"]["base_vs_deadline"]["n_pairs"] == 1
    assert rep3["paired"]["base_vs_deadline"]["regressed"] == 1
    assert rep3["paired"]["pair_success_base_road"]["correct"] == 1
    assert rep3["paired"]["pair_success_base_deadline"]["correct"] == 0
    assert rep3["paired"]["triplet_all_correct"]["total"] == 1
    assert rep3["paired"]["triplet_all_correct"]["correct"] == 0

    # Marginals/delta are identical below, but pair success differs.
    def discriminating_case(aligned):
        case_rows, case_preds = [], {}
        for i in range(2):
            base_ok = (i == 0)
            road_ok = base_ok if aligned else (not base_ok)
            for variant, ok in (("base", base_ok), ("road", road_ok)):
                ident = "case_%s_%d" % (variant, i)
                case_rows.append(mk(ident, "case_pair_%d" % i, variant,
                                    ["A-B"], {"7": 540}))
                case_preds[ident] = json.dumps({
                    "closed_edges": ["A-B"],
                    "deadline_updates": {"7": 540 if ok else 999},
                })
        return case_rows, case_preds

    aligned = score_rows(*discriminating_case(True))["paired"]["base_vs_road"]
    crossed = score_rows(*discriminating_case(False))["paired"]["base_vs_road"]
    assert aligned["base_rate"] == crossed["base_rate"] == 0.5
    assert aligned["other_rate"] == crossed["other_rate"] == 0.5
    assert aligned["mean_delta_joint_exact"] == crossed["mean_delta_joint_exact"] == 0.0
    assert aligned["pair_success"]["correct"] == 1
    assert aligned["pair_success"]["rate"] == 0.5
    assert crossed["pair_success"]["correct"] == 0
    assert crossed["pair_success"]["rate"] == 0.0
    print("SELFTEST OK")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("score", help="score cached predictions (no MLX needed)")
    p.add_argument("--gold", required=True)
    p.add_argument("--pred", required=True)
    p.add_argument("--split", choices=["train", "val", "test"])
    p.add_argument("--strict-schema", action="store_true", help="reject extra prediction keys")
    p.add_argument("--out", help="write full JSON report here")
    p.add_argument("--details-out", help="write per-row JSONL verdicts here")
    p.set_defaults(func=cmd_score)

    p = sub.add_parser("predict", help="generate predictions with 4-bit MLX-VLM (NOT tested here)")
    p.add_argument("--gold", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--split", choices=["train", "val", "test"])
    p.add_argument("--limit", type=int)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--image-root", help="override image base dir (default: gold JSONL parent)")
    p.add_argument("--schema-hint", help="optional text appended to each instruction")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="plan only; no MLX import and no writes")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("export-sft", help="write verified mlx-vlm image+messages SFT JSONL (NOT trained)")
    p.add_argument("--gold", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--split", choices=["train", "val", "test"])
    p.add_argument("--image-root", help="override image base dir (default: gold JSONL parent)")
    p.add_argument("--system", help="optional system message content")
    p.set_defaults(func=cmd_export_sft)

    sub.add_parser("selftest", help="synthetic smoke check (no files, no MLX)").set_defaults(func=cmd_selftest)
    sub.add_parser("status", help="print tested / not-done matrix").set_defaults(func=cmd_status)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 2
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
