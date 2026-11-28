# Local baseline reproducibility record

- Generated (UTC): 2026-11-27T22:10:02Z
- Environment: {"python": "3.14.7", "platform": "macOS-27.0.1-arm64-arm-64bit-Mach-O", "mlx_vlm": "0.8.1"}
- Model: mlx-community/Qwen3-VL-2B-Instruct-4bit (cache: ~/.cache/huggingface/hub/models--mlx-community--Qwen3-VL-2B-Instruct-4bit, weights blob 1,782,040,921 bytes)
- Gold: data/demo/dataset.jsonl, split=test (6 rows, 2 pair_ids x 3 variants)
- Offline flags: HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1 (no network/cloud)

## Commands
- predict: `python3 ./src/evaluate.py predict --gold ./data/demo/dataset.jsonl --out ./results/baseline/predictions.jsonl --model mlx-community/Qwen3-VL-2B-Instruct-4bit --split test --max-tokens 256 --temperature 0.0`
- score:   `python3 ./src/evaluate.py score --gold ./data/demo/dataset.jsonl --pred ./results/baseline/predictions.jsonl --split test --out ./results/baseline/score.json --details-out ./results/baseline/details.jsonl`

## Runtime
- predict wall: 20.472 s (exit 0)
- score wall:   0.047 s (exit 0)

## Accuracy (primary metric: joint_exact = edges_multiset AND deadlines_exact)
- valid: 2/6 (rate 0.333333)
- edges_ordered: 0/6 (rate 0.0)
- edges_multiset: 0/6 (rate 0.0)
- deadlines_exact: 0/6 (rate 0.0)
- joint_exact: 0/6 (rate 0.0)
- joint_strict: 0/6 (rate 0.0)
- status_breakdown: {"ok": 2, "parse_error": 4}
- invalid_or_missing: 4

## By variant (joint_exact)
- base: 0/2
- deadline: 0/2
- road: 0/2

## Paired (BOTH variants correct on same pair_id)
- pair_success_base_road: {"correct": 0, "rate": 0.0, "total": 2}
- pair_success_base_deadline: {"correct": 0, "rate": 0.0, "total": 2}
- triplet_all_correct: {"correct": 0, "rate": 0.0, "total": 2}
- warnings: []

## Observed failures / malformed outputs
- non-ok predictions: 4 of 6
  - id=district-11-base status=parse_error suspected_truncated=True raw='```json\n{\n  "closed_edges": [\n    "13",\n    "14",\n    "15",\n    "16",\n    "17",\n    "18",\n    "19",\n    "20",\n    "21",\n    "22",\n    "23",\n    "24",\n    "25",\n    "26",\n    "27",\n    "28",\n    "29",\n    "30",\n    "31",\n    "32",\n    "33",\n    "34",\n    "35",\n    "36",\n    "37",\n    "38",\n    "39",\n    "40",\n    "41",\n    "42",\n    "43",\n    "44",\n    "45",\n    "46",\n    "47",\n    "48",\n    "49",\n'
  - id=district-11-deadline status=parse_error suspected_truncated=True raw='```json\n{\n  "closed_edges": [\n    "13",\n    "14",\n    "15",\n    "16",\n    "17",\n    "18",\n    "19",\n    "20",\n    "21",\n    "22",\n    "23",\n    "24",\n    "25",\n    "26",\n    "27",\n    "28",\n    "29",\n    "30",\n    "31",\n    "32",\n    "33",\n    "34",\n    "35",\n    "36",\n    "37",\n    "38",\n    "39",\n    "40",\n    "41",\n    "42",\n    "43",\n    "44",\n    "45",\n    "46",\n    "47",\n    "48",\n    "49",\n'
  - id=district-12-road status=parse_error suspected_truncated=True raw='```json\n{\n  "closed_edges": [\n    "11",\n    "11",\n    "11",\n    "11",\n    "11",\n    "11",\n    "11",\n    "11",\n    "11",\n    "11",\n    "11",\n    "11",\n    "11",\n    "11",\n    "11",\n    "11",\n    "11",\n    "11",\n    "11",\n    "11",\n    "11",\n    "11",\n    "11",\n    "11",\n    "11",\n    "11",\n    "11",\n    "11",\n    "11",\n    "11",\n    "11",\n    "11",\n    "11",\n    "11",\n    "11",\n    "11",\n    "11",\n'
  - id=district-12-deadline status=parse_error suspected_truncated=True raw='```json\n{\n  "closed_edges": [\n    "11",\n    "12",\n    "13",\n    "14",\n    "15",\n    "16",\n    "17",\n    "18",\n    "19",\n    "20",\n    "21",\n    "22",\n    "23",\n    "24",\n    "25",\n    "26",\n    "27",\n    "28",\n    "29",\n    "30",\n    "31",\n    "32",\n    "33",\n    "34",\n    "35",\n    "36",\n    "37",\n    "38",\n    "39",\n    "40",\n    "41",\n    "42",\n    "43",\n    "44",\n    "45",\n    "46",\n    "47",\n'

## Notes
- Outcome saved even if poor; no predictions invented. Invalid/truncated outputs never counted correct.
- Routing-under-ground-truth example was NOT run here (teammate handles choosing the example).
- No evaluate.py edits; no cloud/paid jobs; no training.
