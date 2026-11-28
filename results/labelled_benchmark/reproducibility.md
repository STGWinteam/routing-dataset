# V2 final local experiment — frozen model vs fresh local QLoRA

- Generated (UTC): 2026-11-27T23:36:51Z
- Hardware: Apple M4 Pro, macOS arm64, 24 GB unified memory (hw.memsize=25769803776).
- Python: 3.14.7 at python3; mlx_vlm 0.8.1
- Model: mlx-community/Qwen3-VL-2B-Instruct-4bit, cached 4-bit weights; HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1 (no network/cloud).
- Holdout A (synthetic): data/labelled_demo/dataset.jsonl split=test = 18 rows (6 pair_ids x 3 variants; districts 31-36).
- Holdout B (OSM Russia-only): data/osm_labelled_demo/dataset.jsonl split=test = 12 rows (4 pair_ids x 3 variants; osm-moscow-district, osm-moscow-tertiary, osm-spb-center, osm-kazan-center).
- Fresh adapter trained on 75 synthetic train rows ONLY (data/labelled_demo split=train, districts 01-25). OSM never trained on; no old adapter loaded.
- Training caps: 50 iters (max 60), rank 8, alpha 16, batch 1, lr 1e-4, <=12 min, <=20 GB MLX memory.
- BEFORE and AFTER use byte-identical prompt/decode: apply_chat_template(processor, config, instruction, num_images=1); mlx_generate(..., max_tokens=256, temperature=0.0, verbose=False). Only `adapter_path` differs.

## Commands
- export: `python3 './src/evaluate.py' export-sft --gold './data/labelled_demo/dataset.jsonl' --out-dir './results/labelled_benchmark/sft_train' --split train`
- train: `python3 -m mlx_vlm.train --task vlm --algorithm sft --model mlx-community/Qwen3-VL-2B-Instruct-4bit --data './results/labelled_benchmark/sft_train' --train-split train --train-on-completions --batch-size 1 --gradient-accumulation-steps 1 --iters 50 --learning-rate 1e-4 --warmup-steps 2 --lora-rank 8 --lora-alpha 16 --steps-per-report 5 --steps-per-eval 1000 --steps-per-save 50 --max-seq-length 4096 --max-iters 60 --max-minutes 12 --max-memory-gb 20 --progress-file './results/labelled_benchmark/progress.jsonl' --adapter-file './results/labelled_benchmark/adapters/fresh_sft.safetensors'`
- infer baseline_synthetic: `python3 './results/labelled_benchmark/run_v2.py' infer --phase baseline_synthetic --gold './data/labelled_demo/dataset.jsonl' --split test --out './results/labelled_benchmark/baseline_synthetic_raw.jsonl' --info './results/labelled_benchmark/baseline_synthetic_infer_info.json' --adapter none`
- infer baseline_osm: `python3 './results/labelled_benchmark/run_v2.py' infer --phase baseline_osm --gold './data/osm_labelled_demo/dataset.jsonl' --split test --out './results/labelled_benchmark/baseline_osm_raw.jsonl' --info './results/labelled_benchmark/baseline_osm_infer_info.json' --adapter none`
- infer after_synthetic: `python3 './results/labelled_benchmark/run_v2.py' infer --phase after_synthetic --gold './data/labelled_demo/dataset.jsonl' --split test --out './results/labelled_benchmark/after_synthetic_raw.jsonl' --info './results/labelled_benchmark/after_synthetic_infer_info.json' --adapter './results/labelled_benchmark/adapters/fresh_sft.safetensors'`
- infer after_osm: `python3 './results/labelled_benchmark/run_v2.py' infer --phase after_osm --gold './data/osm_labelled_demo/dataset.jsonl' --split test --out './results/labelled_benchmark/after_osm_raw.jsonl' --info './results/labelled_benchmark/after_osm_infer_info.json' --adapter './results/labelled_benchmark/adapters/fresh_sft.safetensors'`
- infer train_diagnostic: `python3 './results/labelled_benchmark/run_v2.py' infer --phase train_diagnostic --gold './data/labelled_demo/dataset.jsonl' --split train --out './results/labelled_benchmark/train_diagnostic_raw.jsonl' --info './results/labelled_benchmark/train_diagnostic_infer_info.json' --adapter './results/labelled_benchmark/adapters/fresh_sft.safetensors'`
- score baseline_synthetic: `python3 './src/evaluate.py' score --gold './data/labelled_demo/dataset.jsonl' --pred './results/labelled_benchmark/baseline_synthetic_raw.jsonl' --split test --out './results/labelled_benchmark/baseline_synthetic_score.json' --details-out './results/labelled_benchmark/baseline_synthetic_details.jsonl'`
- score baseline_osm: `python3 './src/evaluate.py' score --gold './data/osm_labelled_demo/dataset.jsonl' --pred './results/labelled_benchmark/baseline_osm_raw.jsonl' --split test --out './results/labelled_benchmark/baseline_osm_score.json' --details-out './results/labelled_benchmark/baseline_osm_details.jsonl'`
- score after_synthetic: `python3 './src/evaluate.py' score --gold './data/labelled_demo/dataset.jsonl' --pred './results/labelled_benchmark/after_synthetic_raw.jsonl' --split test --out './results/labelled_benchmark/after_synthetic_score.json' --details-out './results/labelled_benchmark/after_synthetic_details.jsonl'`
- score after_osm: `python3 './src/evaluate.py' score --gold './data/osm_labelled_demo/dataset.jsonl' --pred './results/labelled_benchmark/after_osm_raw.jsonl' --split test --out './results/labelled_benchmark/after_osm_score.json' --details-out './results/labelled_benchmark/after_osm_details.jsonl'`
- score train_diagnostic: `python3 './src/evaluate.py' score --gold './data/labelled_demo/dataset.jsonl' --pred './results/labelled_benchmark/train_diagnostic_raw.jsonl' --split train --out './results/labelled_benchmark/train_diagnostic_score.json' --details-out './results/labelled_benchmark/train_diagnostic_details.jsonl'`
- routing baseline_synthetic: `python3 './src/routing.py' './data/labelled_demo/dataset.jsonl' --predictions './results/labelled_benchmark/baseline_synthetic_valid_preds.jsonl' --json --out './results/labelled_benchmark/baseline_synthetic_routing.json'`
- routing baseline_osm: `python3 './src/routing.py' './data/osm_labelled_demo/dataset.jsonl' --predictions './results/labelled_benchmark/baseline_osm_valid_preds.jsonl' --json --out './results/labelled_benchmark/baseline_osm_routing.json'`
- routing after_synthetic: `python3 './src/routing.py' './data/labelled_demo/dataset.jsonl' --predictions './results/labelled_benchmark/after_synthetic_valid_preds.jsonl' --json --out './results/labelled_benchmark/after_synthetic_routing.json'`
- routing after_osm: `python3 './src/routing.py' './data/osm_labelled_demo/dataset.jsonl' --predictions './results/labelled_benchmark/after_osm_valid_preds.jsonl' --json --out './results/labelled_benchmark/after_osm_routing.json'`

## Wall time and peak memory
- train wall: 457.634 s; adapter bytes: 34913190; train reports: 10; max active MLX mem: 3.654 GB; max reported peak mem: 19.647776306 GB
- infer baseline_synthetic: wall=103.03 s, mx_peak=2.882 GB, rss_peak=2.454 GB, rows=18, failures=0
- infer baseline_osm: wall=66.648 s, mx_peak=2.882 GB, rss_peak=2.453 GB, rows=12, failures=0
- infer after_synthetic: wall=82.861 s, mx_peak=3.294 GB, rss_peak=2.493 GB, rows=18, failures=0
- infer after_osm: wall=55.053 s, mx_peak=3.285 GB, rss_peak=2.49 GB, rows=12, failures=0
- infer train_diagnostic: wall=343.553 s, mx_peak=3.294 GB, rss_peak=2.492 GB, rows=75, failures=0

## TRAIN quality (loss curve for charts) — fit to training data, NOT test quality
- (iteration, train_loss, active_memory_gb) points: [[5, 0.6409586881979917, 3.654], [10, 0.5966918436686198, 3.654], [15, 0.04636729986239702, 3.654], [20, 0.12750844319661458, 3.654], [25, 0.17146533468495245, 3.654], [30, 0.015624379002770711, 3.654], [35, 0.13412453471750452, 3.654], [40, 0.19098790486653647, 3.654], [45, 0.03319977630268444, 3.654], [50, 0.08254136794652694, 3.654]]
- Full curve: results/labelled_benchmark/progress.jsonl (chart source). Low train loss only shows fit to the 75 training rows; the held-out scores below are the real quality.

## Test quality BEFORE vs AFTER (primary: joint_exact = edges_multiset AND deadlines_exact)
| Phase | valid | edges_multiset | deadlines_exact | joint_exact | pair_success base-road | pair_success base-deadline | triplet_all_correct |
|---|---|---|---|---|---|---|---|
| baseline_synthetic | 4/18 | 1/18 | 2/18 | 0/18 | 0/6 | 0/6 | 0/6 |
| baseline_osm | 5/12 | 0/12 | 4/12 | 0/12 | 0/4 | 0/4 | 0/4 |
| after_synthetic | 18/18 | 13/18 | 18/18 | 13/18 | 1/6 | 6/6 | 1/6 |
| after_osm | 12/12 | 8/12 | 12/12 | 8/12 | 0/4 | 4/4 | 0/4 |
| train_diagnostic | 75/75 | 58/75 | 75/75 | 58/75 | 8/25 | 25/25 | 8/25 |

## Per-variant joint_exact
- baseline_synthetic: {"base": "0/6", "deadline": "0/6", "road": "0/6"}
- baseline_osm: {"base": "0/4", "deadline": "0/4", "road": "0/4"}
- after_synthetic: {"base": "6/6", "deadline": "6/6", "road": "1/6"}
- after_osm: {"base": "4/4", "deadline": "4/4", "road": "0/4"}
- train_diagnostic: {"base": "25/25", "deadline": "25/25", "road": "8/25"}

## Model answer counts / validity / closure IDs on positives
- baseline_synthetic: rows=18, answers_produced=18, valid_json=4, suspected_truncated=14, closure_positives=6, closure_multiset_exact=1, deadline_positives=6, deadline_exact=1
- baseline_osm: rows=12, answers_produced=12, valid_json=5, suspected_truncated=7, closure_positives=4, closure_multiset_exact=0, deadline_positives=4, deadline_exact=2
- after_synthetic: rows=18, answers_produced=18, valid_json=18, suspected_truncated=0, closure_positives=6, closure_multiset_exact=1, deadline_positives=6, deadline_exact=6
- after_osm: rows=12, answers_produced=12, valid_json=12, suspected_truncated=0, closure_positives=4, closure_multiset_exact=0, deadline_positives=4, deadline_exact=4
- train_diagnostic: rows=75, answers_produced=75, valid_json=75, suspected_truncated=0, closure_positives=25, closure_multiset_exact=8, deadline_positives=25, deadline_exact=25
- Per-row gold vs predicted closed-edge IDs and deadline IDs: results/labelled_benchmark/<phase>_structured.jsonl.

## Routing on the true graph vs VALID model edits

- Scenario scope corrected to holdout test rows only: synthetic=18, OSM=12 (the previous aggregate used all split rows in the baseline denominator).
- baseline_synthetic: valid_edits=4, invalid_excluded=14; baseline feasible=18/18 served=450/450 | model feasible=2/4 served=50/102 missed=0 unserved=52
- baseline_osm: valid_edits=5, invalid_excluded=7; baseline feasible=10/12 served=261/276 | model feasible=0/5 served=6/115 missed=0 unserved=109
- after_synthetic: valid_edits=18, invalid_excluded=0; baseline feasible=18/18 served=450/450 | model feasible=18/18 served=450/450 missed=0 unserved=0
- after_osm: valid_edits=12, invalid_excluded=0; baseline feasible=10/12 served=261/276 | model feasible=10/12 served=261/276 missed=0 unserved=0
- Invalid outputs were never substituted as no-edit answers. Compact per-row: <phase>_routing_aggregate.json; raw: <phase>_routing.json.

## Closure IDs on positives (compact)
- baseline_synthetic: [{"id": "district-31-road", "gold": ["e05"], "pred": ["e05"], "exact": true, "status": "ok"}, {"id": "district-32-road", "gold": ["e08"], "pred": [], "exact": false, "status": "parse_error"}, {"id": "district-33-road", "gold": ["e04"], "pred": ["e06"], "exact": false, "status": "ok"}, {"id": "district-34-road", "gold": ["e18"], "pred": [], "exact": false, "status": "parse_error"}, {"id": "district-35-road", "gold": ["e03"], "pred": [], "exact": false, "status": "parse_error"}, {"id": "district-36-road", "gold": ["e31"], "pred": [], "exact": false, "status": "parse_error"}]
- baseline_osm: [{"id": "osm-moscow-district-road", "gold": ["e03"], "pred": [], "exact": false, "status": "parse_error"}, {"id": "osm-moscow-tertiary-road", "gold": ["e04"], "pred": [], "exact": false, "status": "parse_error"}, {"id": "osm-spb-center-road", "gold": ["e03"], "pred": ["e01", "e02", "e03", "e04", "e05", "e06", "e07", "e08", "e09", "e10", "e11", "e12"], "exact": false, "status": "ok"}, {"id": "osm-kazan-center-road", "gold": ["e03"], "pred": [], "exact": false, "status": "parse_error"}]
- after_synthetic: [{"id": "district-31-road", "gold": ["e05"], "pred": [], "exact": false, "status": "ok"}, {"id": "district-32-road", "gold": ["e08"], "pred": ["e08"], "exact": true, "status": "ok"}, {"id": "district-33-road", "gold": ["e04"], "pred": ["e06"], "exact": false, "status": "ok"}, {"id": "district-34-road", "gold": ["e18"], "pred": [], "exact": false, "status": "ok"}, {"id": "district-35-road", "gold": ["e03"], "pred": ["e01"], "exact": false, "status": "ok"}, {"id": "district-36-road", "gold": ["e31"], "pred": [], "exact": false, "status": "ok"}]
- after_osm: [{"id": "osm-moscow-district-road", "gold": ["e03"], "pred": [], "exact": false, "status": "ok"}, {"id": "osm-moscow-tertiary-road", "gold": ["e04"], "pred": [], "exact": false, "status": "ok"}, {"id": "osm-spb-center-road", "gold": ["e03"], "pred": [], "exact": false, "status": "ok"}, {"id": "osm-kazan-center-road", "gold": ["e03"], "pred": [], "exact": false, "status": "ok"}]
- train_diagnostic: [{"id": "district-01-road", "gold": ["e08"], "pred": ["e10"], "exact": false, "status": "ok"}, {"id": "district-02-road", "gold": ["e28"], "pred": [], "exact": false, "status": "ok"}, {"id": "district-03-road", "gold": ["e01"], "pred": ["e01"], "exact": true, "status": "ok"}, {"id": "district-04-road", "gold": ["e17"], "pred": ["e17"], "exact": true, "status": "ok"}, {"id": "district-05-road", "gold": ["e31"], "pred": [], "exact": false, "status": "ok"}, {"id": "district-06-road", "gold": ["e26"], "pred": [], "exact": false, "status": "ok"}, {"id": "district-07-road", "gold": ["e26"], "pred": [], "exact": false, "status": "ok"}, {"id": "district-08-road", "gold": ["e16"], "pred": [], "exact": false, "status": "ok"}, {"id": "district-09-road", "gold": ["e12"], "pred": ["e10"], "exact": false, "status": "ok"}, {"id": "district-10-road", "gold": ["e01"], "pred": ["e01"], "exact": true, "status": "ok"}, {"id": "district-11-road", "gold": ["e03"], "pred": ["e01"], "exact": false, "status": "ok"}, {"id": "district-12-road", "gold": ["e10"], "pred": ["e10"], "exact": true, "status": "ok"}, {"id": "district-13-road", "gold": ["e09"], "pred": ["e09"], "exact": true, "status": "ok"}, {"id": "district-14-road", "gold": ["e26"], "pred": [], "exact": false, "status": "ok"}, {"id": "district-15-road", "gold": ["e33"], "pred": [], "exact": false, "status": "ok"}, {"id": "district-16-road", "gold": ["e06"], "pred": ["e06"], "exact": true, "status": "ok"}, {"id": "district-17-road", "gold": ["e29"], "pred": [], "exact": false, "status": "ok"}, {"id": "district-18-road", "gold": ["e18"], "pred": [], "exact": false, "status": "ok"}, {"id": "district-19-road", "gold": ["e26"], "pred": [], "exact": false, "status": "ok"}, {"id": "district-20-road", "gold": ["e06"], "pred": ["e06"], "exact": true, "status": "ok"}, {"id": "district-21-road", "gold": ["e03"], "pred": ["e01"], "exact": false, "status": "ok"}, {"id": "district-22-road", "gold": ["e29"], "pred": [], "exact": false, "status": "ok"}, {"id": "district-23-road", "gold": ["e05"], "pred": ["e05"], "exact": true, "status": "ok"}, {"id": "district-24-road", "gold": ["e03"], "pred": ["e05"], "exact": false, "status": "ok"}, {"id": "district-25-road", "gold": ["e23"], "pred": ["e26"], "exact": false, "status": "ok"}]
- Full per-row detail: <phase>_structured.jsonl; compact file: closure_ids_positives.json.
## Artifacts
- results/labelled_benchmark/: run_log.txt, progress.jsonl, summary_counts.json, reproducibility.md, sft_train/train.jsonl, adapters/fresh_sft.safetensors, and per phase: <phase>_raw.jsonl, <phase>_infer_info.json, <phase>_score.json, <phase>_details.jsonl, <phase>_score_stdout.json, <phase>_structured.jsonl, <phase>_valid_preds.jsonl, <phase>_routing.json, <phase>_routing_aggregate.json.

## Known conditions / notes
- Generate-only evaluation: T=0, max_tokens=256. Truncated or non-JSON outputs are counted invalid, never repaired or invented.
- Hidden `scenario` was used only by routing.py as ground truth; it was never sent to the model. Model input = instruction text + image pixels only.
- No tuning on held-out data; no cloud/paid jobs; V1 results (results/baseline, results/qlora) untouched; no source/data edits; no queue edits; no nested agents.
- Result saved even if poor; invalid outputs never counted correct.
- Errors: none recorded.
