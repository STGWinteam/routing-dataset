# Gen3 prep plan (awaiting data + green light)

Status: PREP ONLY. No training, no evaluation, no data opening. All expected datasets are ABSENT as of the single readiness check; wait for the worker notification and explicit green light. Do not poll.

## Scope / hard constraints
- Write ONLY `results/gen3/**`. Reuse existing venv Python, cached `mlx-community/Qwen3-VL-2B-Instruct-4bit`, and `results/labelled_benchmark/run_v2.py infer` for byte-identical T=0 prompt/decode. No source/data edits, no cloud, no nested agents.
- Starting adapter for BOTH arms is the selected `results/adaptive/adapters/gen2_random.safetensors` — and NO other prior cases/data are used. Gen1/Gen2 train rows are not reused.
- **OSM is strictly held out**: no OSM rows or files in any training, normalization, model selection, prompt tuning, or configuration choice. OSM is touched only in the final frozen-model comparison stage (see below). No OSM overlap by construction will be recorded.
- No fourth generation.

## Expected inputs (not present yet)
- `data/contrast_gen3/train_contrast/dataset.jsonl` (~36 rows; moved-mark `road_shift` contrast on related positive pairs)
- `data/contrast_gen3/train_control/dataset.jsonl` (~36 rows; normal/control closures)
- `data/contrast_gen3/test/dataset.jsonl` (~8–10 groups; base, road, road_shift, deadline)
- `data/osm_independent/dataset.jsonl` (separate worker; unseen Russian regions, standard test-only triples)
On arrival: validate schema, variant set, group mapping, equal arm sizes and image presence; stop before training if ambiguous.

## Two matched Gen3 branches
- `gen3_control`: continue Gen2 RANDOM weights via official `--resume-adapter-file` into a NEW adapter; fresh optimizer (no resume state).
- `gen3_contrast`: identical continuation from the SAME Gen2 RANDOM adapter.
- Matched: same N rows/arm (deterministic truncation to common count), same seed 11, same 30 iters, rank 8, alpha 16, batch 1, lr 1e-4, warmup 2, `max_seq_length=4096`, <=20 GB, <=12 min per arm, strictly sequential on the single GPU. Actual counts/times/memory/loss recorded; loss is train quality, never test quality.

## Synthetic comparison (after green light, before any OSM work)
- Evaluate Gen2 RANDOM, gen3_control, gen3_contrast on the SAME new synthetic test rows with identical T=0 prompt/decode.
- Primary metric: `both_positive_roads_exact` — for each group, BOTH `road` and `road_shift` variants must be joint-exact (closed-edge multiset AND deadlines) on the same scene. Report correct/total groups.
- Standard metrics: valid JSON, joint_exact, per-variant counts (base, road, road_shift, deadline), both evaluate.py pair metrics, triplet, deadline retention, raw responses. Invalid outputs never repaired/counted.

## Independent OSM stage (only after configs and models are frozen)
- Requires synthetic comparison record to exist and all five adapters present. Never used for selection or tuning.
- Evaluate Gen1, both Gen2, both Gen3 on the SAME independent OSM rows with unchanged graph-free inputs (image pixels + instruction only; no scenario graph). Record per-model counts, both pair metrics, runtimes, and no-overlap-by-construction note.
- Supplementary graph prompt ablation is NOT part of prep; only if explicitly requested later, after scoring.

## Readiness
- Gen1, Gen2 targeted, Gen2 random adapters present; Gen2 random is the sole Gen3 starting point.
- `results/gen3/run_gen3.py` prepared independently; no execution.
- Expected contrast/control/test and independent OSM datasets absent; awaiting notification + green light.
