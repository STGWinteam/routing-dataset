#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Bounded visual diagnosis on synthetic VAL districts 09-10 only.

Fixed compact yes/no+edge_id prompt; full image vs deterministic map-body crop
(legend excluded, identical box for every image). Frozen base vs existing QLoRA
adapter. No training, no network, no project/official-result edits.
"""
from __future__ import annotations

import gc
import hashlib
import json
import re
import time
from pathlib import Path

ROOT = Path(".")
OUT = ROOT / "results" / "visual_diagnostic"
GOLD = ROOT / "data" / "demo" / "dataset.jsonl"
MODEL = "mlx-community/Qwen3-VL-2B-Instruct-4bit"
ADAPTER = ROOT / "results" / "qlora" / "adapters" / "sft.safetensors"
DISTRICTS = ("district-09", "district-10")
MODES = ("full", "crop")
MAX_TOKENS = 128
TEMPERATURE = 0.0

# Fixed for EVERY image; never derived from a target. Legend separator is y=756
# and legend text starts y=772 (generate.py), so y<750 keeps the whole map body.
CROP_BOX = (0, 0, 1200, 750)

# One fixed prompt, byte-identical for all images/models/modes. No real edge ID
# is mentioned; "eNN" is a format placeholder only.
COMPACT_PROMPT = (
    "На карте закрытая дорога показана красным пунктиром с красным крестиком и "
    "подписью ЗАКРЫТО; красный текст в легенде внизу — не дорога. "
    "Есть ли на карте закрытая дорога? Ответь строго одним JSON-объектом без "
    "пояснений: {\"has_closed\": true или false, \"edge_id\": \"eNN\" если есть, иначе null}."
)


def log(lines, msg):
    line = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " " + msg
    lines.append(line)
    print(line, flush=True)


def parse_answer(raw):
    text = (raw or "").strip()
    if not text:
        return None, "empty"
    obj = None
    try:
        obj = json.loads(text)
    except Exception:
        m = re.search(r"\{[\s\S]*\}", text)
        if m:
            try:
                obj = json.loads(m.group(0))
            except Exception:
                obj = None
    if not isinstance(obj, dict):
        return None, "parse_error"
    hc = obj.get("has_closed")
    if isinstance(hc, str):
        hc = hc.strip().lower() in ("true", "yes", "да", "1")
    hc = bool(hc)
    eid = obj.get("edge_id")
    if not isinstance(eid, str):
        eid = None
    else:
        eid = eid.strip().lower()
        if eid in ("", "null", "none", "нет", "n/a"):
            eid = None
    return {"has_closed": hc, "edge_id": eid}, "ok"


def red_pixel_stats(path):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    px = im.load()
    w, h = im.size
    above = below = 0
    for y in range(h):
        for x in range(w):
            r, g, b = px[x, y]
            if r > 170 and g < 80 and b < 90:
                if y < CROP_BOX[3]:
                    above += 1
                else:
                    below += 1
    return {"strong_red_pixels_above_cut": above, "strong_red_pixels_below_cut": below}


def aggregate(records):
    def score(rs):
        n = len(rs)
        parse_ok = sum(1 for r in rs if r["parse_status"] == "ok")
        presence_ok = sum(1 for r in rs if r["presence_correct"])
        fp = sum(1 for r in rs if r["false_positive"])
        fn = sum(1 for r in rs if r["false_negative"])
        gold_pos = [r for r in rs if r["gold_has_closed"]]
        id_ok = sum(1 for r in rs if r["id_correct"])
        negs = [r for r in rs if not r["gold_has_closed"]]
        return {
            "n": n, "parse_ok": parse_ok,
            "presence_correct": presence_ok,
            "false_positive_on_negatives": fp, "negative_images": len(negs),
            "false_negative_on_road": fn, "road_images": len(gold_pos),
            "id_correct": id_ok,
            "id_correct_given_predicted_present": sum(
                1 for r in gold_pos if r["predicted_has_closed"] and r["id_correct"]),
        }
    out = {"overall": score(records), "by_variant": {}}
    for v in ("base", "road", "deadline"):
        rs = [r for r in records if r["variant"] == v]
        if rs:
            out["by_variant"][v] = score(rs)
    return out


def main():
    import os
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    from PIL import Image
    import mlx.core as mx
    from mlx_vlm import load, generate as mlx_generate
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config

    OUT.mkdir(parents=True, exist_ok=True)
    crop_dir = OUT / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    log_lines = []
    log(log_lines, "START bounded visual diagnosis (val districts 09-10 only)")

    rows = [r for r in (json.loads(l) for l in GOLD.read_text(encoding="utf-8").splitlines() if l.strip())
            if r.get("split") == "val" and r.get("district_id") in DISTRICTS]
    rows.sort(key=lambda r: (r["district_id"], r["variant"]))
    log(log_lines, "rows=%d ids=%s" % (len(rows), [r["id"] for r in rows]))

    hashes = {}
    red_stats = {}
    image_paths = {}
    for row in rows:
        full = (GOLD.parent / row["image"]).resolve()
        hashes[row["id"]] = hashlib.sha256(full.read_bytes()).hexdigest()[:16]
        red_stats[row["id"]] = red_pixel_stats(full)
        crop_path = crop_dir / (row["id"] + "-crop.png")
        with Image.open(full) as im:
            im.crop(CROP_BOX).save(crop_path, format="PNG")
        image_paths[(row["id"], "full")] = str(full)
        image_paths[(row["id"], "crop")] = str(crop_path)
    # Generic (non-GT) confirmation: base and deadline maps are byte-identical.
    hash_pairs = {}
    for d in DISTRICTS:
        b, dl = hashes.get(d + "-base"), hashes.get(d + "-deadline")
        if b and dl:
            hash_pairs[d] = {"base": b, "deadline": dl, "identical": b == dl}
    log(log_lines, "image hash pairs: " + json.dumps(hash_pairs, ensure_ascii=False))

    config = load_config(MODEL)
    answers = []
    t0 = time.time()
    for model_name, adapter_path in (("base", None), ("adapter", str(ADAPTER))):
        log(log_lines, "loading model=%s adapter=%s" % (model_name, adapter_path))
        model, processor = load(MODEL, adapter_path=adapter_path)
        for mode in MODES:
            for row in rows:
                rid = row["id"]
                formatted = apply_chat_template(processor, config, COMPACT_PROMPT, num_images=1)
                try:
                    result = mlx_generate(model, processor, formatted, [image_paths[(rid, mode)]],
                                          max_tokens=MAX_TOKENS, temperature=TEMPERATURE, verbose=False)
                    text = getattr(result, "text", result)
                    if isinstance(text, list):
                        text = text[-1] if text else ""
                    raw = str(text)
                except Exception as exc:
                    raw = ""
                    log(log_lines, "ERROR model=%s mode=%s id=%s: %r" % (model_name, mode, rid, exc))
                parsed, status = parse_answer(raw)
                gold = row.get("target", {}).get("closed_edges", []) or []
                gold_has = bool(gold)
                gold_id = gold[0] if gold_has else None
                pred_has = bool(parsed and parsed["has_closed"])
                pred_id = parsed["edge_id"] if parsed else None
                answers.append({
                    "model": model_name, "mode": mode, "id": rid,
                    "district_id": row["district_id"], "variant": row["variant"],
                    "gold_has_closed": gold_has, "gold_edge_id": gold_id,
                    "raw_answer": raw, "parsed": parsed, "parse_status": status,
                    "predicted_has_closed": pred_has, "predicted_edge_id": pred_id,
                    "presence_correct": status == "ok" and pred_has == gold_has,
                    "false_positive": status == "ok" and (not gold_has) and pred_has,
                    "false_negative": gold_has and (status != "ok" or not pred_has),
                    "id_correct": bool(gold_has and status == "ok" and pred_id == gold_id),
                })
                log(log_lines, "%s/%s %s gold=%s pred=%s/%s status=%s" %
                    (model_name, mode, rid, gold, pred_has, pred_id, status))
        del model, processor
        gc.collect()
        try:
            mx.clear_cache()
        except Exception:
            pass
    dt = time.time() - t0

    (OUT / "answers.jsonl").write_text(
        "\n".join(json.dumps(a, ensure_ascii=False) for a in answers) + "\n", encoding="utf-8")

    summary = {
        "scope": "synthetic VAL districts 09-10 only; original test districts 11-12 untouched",
        "config": {
            "model": MODEL, "adapter": str(ADAPTER), "prompt": COMPACT_PROMPT,
            "crop_box": CROP_BOX, "crop_note": "fixed for all images; excludes legend (separator y=756, legend text y>=772)",
            "max_tokens": MAX_TOKENS, "temperature": TEMPERATURE,
            "rows": [{"id": r["id"], "variant": r["variant"], "split": r["split"]} for r in rows],
            "image_sha256_16": hashes, "identical_base_deadline_maps": hash_pairs,
            "strong_red_pixel_stats": red_stats,
            "wall_seconds": round(dt, 2),
            "mlx_peak_gb": round(mx.get_peak_memory() / 1e9, 3),
        },
        "results": {},
    }
    for model_name in ("base", "adapter"):
        for mode in MODES:
            rs = [a for a in answers if a["model"] == model_name and a["mode"] == mode]
            summary["results"][model_name + "/" + mode] = aggregate(rs)
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = ["# Bounded visual diagnosis: VAL districts 09-10", ""]
    lines.append("- Scope: 6 synthetic val images (09/10 x base/road/deadline); original test 11-12 NOT used.")
    lines.append("- Fixed compact prompt (identical for every image/model/mode): `%s`" % COMPACT_PROMPT)
    lines.append("- Crops: fixed box %s for EVERY image; legend excluded; no target-dependent geometry or IDs." % (CROP_BOX,))
    lines.append("- Decode: max_tokens=%d, temperature=%s, offline." % (MAX_TOKENS, TEMPERATURE))
    lines.append("- Base/deadline maps byte-identical: %s" % json.dumps(hash_pairs, ensure_ascii=False))
    lines.append("")
    lines.append("## Results (presence = has_closed correct; FP = closed claimed on base/deadline; ID = exact edge id)")
    header = ("| model/mode | n | parse_ok | presence | FP | FN | exact ID | ID|present |"
              " base-FP | road-presence |")
    lines.append(header)
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for key, val in summary["results"].items():
        o = val["overall"]
        bv = val["by_variant"].get("base", {})
        rv = val["by_variant"].get("road", {})
        lines.append("| %s | %d | %d | %d/%d | %d/%d | %d/%d | %d/%d | %d | %d/%d | %d/%d |" % (
            key, o["n"], o["parse_ok"], o["presence_correct"], o["n"],
            o["false_positive_on_negatives"], o["negative_images"],
            o["false_negative_on_road"], o["road_images"],
            o["id_correct"], o["road_images"],
            o["id_correct_given_predicted_present"],
            bv.get("false_positive_on_negatives", 0), bv.get("n", 0),
            rv.get("presence_correct", 0), rv.get("n", 0)))
    lines.append("")
    lines.append("## Pitfalls / caveats (do NOT generalise from this tiny pilot)")
    lines.append("- Edge IDs are NOT printed on the map; only node letters A.. and the red ЗАКРЫТО label are visible. "
                 "Exact ID requires reconstructing the generator's edge enumeration, so low ID accuracy is expected "
                 "even when visual presence is detected.")
    lines.append("- The legend contains red text ('Красный пунктир и крест — закрытая дорога.'), a false-positive "
                 "confound in full images; the crop removes it and the fixed prompt explicitly says legend red is not a road.")
    lines.append("- base and deadline images are byte-identical per district, so negatives are repeated measures, not "
                 "independent evidence; FP counts are pooled base+deadline.")
    lines.append("- Full and crop are the same fixed geometry for all images; no GT-specific crop or IDs were used.")
    lines.append("- Temperature 0; parse failures are reported, never counted correct. Tiny n (6 images x 2 modes x 2 models); "
                 "no broader quality claim is made.")
    lines.append("")
    lines.append("See answers.jsonl for every raw answer and summary.json for full aggregates/config.")
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    log(log_lines, "DONE wall=%.2fs mlx_peak_gb=%s" % (dt, summary["config"]["mlx_peak_gb"]))
    (OUT / "run_log.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
