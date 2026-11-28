# Adaptive Gen2/Gen3 prep plan (awaiting data dependency)

Status: PREP IN PROGRESS; blocked only on the parallel generator worker delivering:
- `data/adaptive/train_gen2/dataset.jsonl` (~60–75 train rows, manifest with per-group `{id, arm}` — confirm the exact key and arm labels on arrival)
- `data/adaptive/dev/dataset.jsonl` (~18 grouped rows)
- `data/adaptive/final/dataset.jsonl` (~30 blind rows)

No polling. On delivery announcement: validate schema, manifest key, arm labels, group→row mapping, and equal arm sizes before any training.

## Ownership / constraints
- Write scope ONLY `results/adaptive/` plus isolated temp. No source/data edits. Generator CLI only after ownership is explicitly coordinated with the lead; not invoked here.
- No queue edits, no nested agents, no cloud/paid jobs. GPU/MLX context exclusively mine during each run; the two training runs are strictly sequential.
- Caps per round: <=20 GB MLX memory, ~12 min wall, 25–35 steps (default 30), `max_seq_length=4096` (Gen1 default 2048 truncated image placeholders).
- Never train on old Gen1 test rows (`data/labelled_demo` split=test districts 31-36, OSM holdout) or on dev/final rows. Gen1 train source: `data/labelled_demo` split=train (75 rows, districts 01-25, seed 11), adapter at `results/labelled_benchmark/adapters/fresh_sft.safetensors`.
- FINAL IS SEALED: do not open or score `data/adaptive/final/dataset.jsonl` until the lead selects an adapter and gives the green light.

## Reusable code / schemas
- Base runner: `results/labelled_benchmark/run_v2.py` — its `infer` subcommand is reused verbatim so Gen1/Gen2 prompts and decoding are byte-identical: `apply_chat_template(processor, config, instruction, num_images=1)` then `mlx_generate(max_tokens=256, temperature=0.0, verbose=False)`, only `adapter_path` differs.
- Row contract (src/evaluate.py): `id`, `district_id`, `pair_id`, `variant` in {base,road,deadline}, `split`, `image`, `instruction`, `target` {closed_edges, deadline_updates}, optional `scenario`. Validate on arrival; refuse rows with missing target/image.
- `evaluate.py export-sft` and `evaluate.py score` are used for data prep and scoring.

## Two matched Gen2 branches (replaces the earlier single branch)
Both branches are matched by construction; unequal compute is never presented as a comparison:
1. `gen2_targeted`: continue Gen1 trainable weights via official `--resume-adapter-file <Gen1 adapter>` into a NEW adapter under `results/adaptive/adapters/`.
2. `gen2_random`: same continuation from the SAME Gen1 adapter, same arm size N, same config, same `--seed`, same iteration count, separate adapter file.
- Common controls: fresh optimizer for both (no `--resume-state` exists from Gen1), rank 8/alpha 16, batch 1, lr 1e-4, warmup 2, `max_seq_length=4096`, 30 iters (bounded 25–35), 20 GB / 12 min caps, deterministic row ordering and identical N triplets/updates per arm. Actual available/used counts recorded per arm.
- If arm sizes differ, truncate deterministically to the common N and record; if mapping or labels are ambiguous, stop before training and report rather than guess.
- Fallback only if resume is unsafe in practice: declare a separate adapter trained on Gen1's 75 rows + one arm's rows with the same schedule; never mix it into the matched comparison without stating so.

## Common dev evaluation
- Normalize dev rows to a scored copy under `results/adaptive/inputs/` (source data untouched).
- Run Gen1, gen2_targeted, gen2_random on the SAME dev copy with identical T=0 prompt/decode.
- Log per adapter: valid-JSON count, joint_exact, road exact (road variant joint_exact), road pair success (base+road correct on same pair_id), deadline-positive retention and deadline-negative retention, per-variant counts, per-row raw responses. Invalid/truncated outputs are never repaired or counted correct.
- Results: `dev_comparison.json` and `dev_comparison.md`.

## Gen3 / final gating
- Gen3 only after explicit lead agreement on a dev trigger: unresolved weakness AND a meaningful new intervention. No automatic Gen3.
- Final: after lead selects an adapter, compare Gen1 vs selected on identical unseen final rows; add frozen baseline if time permits. Russian OSM retest separately (already seen in the project benchmark; no OSM rows in any training set).
- Record chronology, training source IDs/seeds per arm, caps, wall time, peak memory, loss curve (train quality only, never test quality), raw responses, and both Markdown + JSON records.

## Readiness
- Gen1 adapter/config present (34,913,190 bytes). Trainer flags verified: `--resume-adapter-file`, `--seed`, `--max-seq-length`, `--max-minutes`, `--max-memory-gb`, `--iters`, `--steps-per-save`, `--progress-file`, `--adapter-file`.
- `results/adaptive/PREP_PLAN.md` present; runner `run_adaptive.py` prepared independently. All three adaptive datasets ABSENT. Awaiting generator worker notification.
