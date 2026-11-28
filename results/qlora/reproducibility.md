# Local QLoRA pilot reproducibility record

- Generated (UTC): 2026-11-27T22:22:29Z
- Python: 3.14.7 (python3)
- Model: mlx-community/Qwen3-VL-2B-Instruct-4bit (cached 4-bit weights; HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1)
- Gold: data/demo/dataset.jsonl split=train for SFT (24 rows, districts 01-08); split=test for evaluation (6 rows, districts 11-12). Test rows were NEVER used in training; no validation was optimised on.

## Commands
- export: `python3 './src/evaluate.py' export-sft --gold './data/demo/dataset.jsonl' --out-dir './results/qlora/sft_train' --split train`
- train: `python3 -m mlx_vlm.train --task vlm --algorithm sft --model mlx-community/Qwen3-VL-2B-Instruct-4bit --data './results/qlora/sft_train' --train-split train --train-on-completions --batch-size 1 --gradient-accumulation-steps 1 --iters 20 --learning-rate 1e-4 --warmup-steps 2 --lora-rank 8 --lora-alpha 16 --steps-per-report 5 --steps-per-eval 1000 --steps-per-save 20 --max-iters 25 --max-minutes 12 --max-memory-gb 20 --progress-file './results/qlora/progress.jsonl' --adapter-file './results/qlora/adapters/sft.safetensors'`
- score: `python3 './src/evaluate.py' score --gold './data/demo/dataset.jsonl' --pred './results/qlora/predictions_adapter.jsonl' --split test --out './results/qlora/score.json' --details-out './results/qlora/details.jsonl'`
- predict adapter: mlx_vlm.load(MODEL, adapter_path=ADAPTER); apply_chat_template(processor, config, prompt, num_images=1); generate(max_tokens=256, temperature=0.0, verbose=False) -- identical prompt/decode to baseline

## Wall time and memory
- export wall: 0.040 s
- train wall: 80.766 s
- predict wall: 13.557 s
- score wall: 0.042 s
- train adapter bytes: 34913190
- inference MLX peak memory: 3.254 GB; process peak RSS: 2.281 GB
- train active MLX memory per report (GB): [2.495, 2.495, 2.495, 2.495]; max 2.495 GB

## Adapter accuracy on the same six test rows (primary metric: joint_exact)
- valid: 6/6 (rate 1.0)
- edges_ordered: 4/6 (rate 0.666667)
- edges_multiset: 4/6 (rate 0.666667)
- deadlines_exact: 6/6 (rate 1.0)
- joint_exact: 4/6 (rate 0.666667)
- joint_strict: 4/6 (rate 0.666667)
- status_breakdown: {"ok": 6}
- pair_success_base_road: {"correct": 0, "rate": 0.0, "total": 2}
- pair_success_base_deadline: {"correct": 2, "rate": 1.0, "total": 2}
- triplet_all_correct: {"correct": 0, "rate": 0.0, "total": 2}

## Baseline (frozen model, results/baseline/score.json) for comparison
- baseline joint_exact: 0/6; pair_success_base_road={"correct": 0, "rate": 0.0, "total": 2}; pair_success_base_deadline={"correct": 0, "rate": 0.0, "total": 2}

## Per-row status
- id=district-11-base status=ok
- id=district-11-road status=ok
- id=district-11-deadline status=ok
- id=district-12-base status=ok
- id=district-12-road status=ok
- id=district-12-deadline status=ok

## Notes
- No project source edits; model weights stay in cache; no cloud/paid jobs; no nested agents; no queue edits.
- Exact results reported even if zero. Invalid/truncated outputs are never counted correct.
