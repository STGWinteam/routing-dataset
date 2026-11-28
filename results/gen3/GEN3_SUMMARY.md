# Gen3 — results and blockers

Status: `synthetic` and gated `osm` both completed with errors=[]; no fourth generation; no graph ablation; no cloud; no fourth training.

## Generator contribution (primary)
- Matched arms verified before training: 45 rows each, 12 base, 12 deadline, 21 positive-closure rows; identical 36-row core plus 9 moved-mark `road_shift` on contrast vs 9 new unpaired road-only districts on control from the same layout strata. Strict runner gates confirmed total/base/deadline/positive counts equal, `train` original split on both arms, `test` on new test, and empty train↔test district/pair overlap.
- New synthetic test: 40 rows / 10 groups (base, road, road_shift, deadline), layout regular 5 / irregular 5, consequence contrasting 8 / ordinary 2.
- Independent OSM: 24 rows / 8 groups in new Russian cities, never used for training, normalization, selection or prompt tuning.

## Synthetic comparison (40 rows, 10 groups; identical T=0 prompt/decode)
| Adapter | valid | joint_exact | base | deadline | road | road_shift | BOTH positive roads | pair(base,road) | pair(base,deadline) | infer s |
|---|---|---|---|---|---|---|---|---|---|---|
| Gen2 RANDOM | 40/40 | 34/40 | 10/10 | 10/10 | 5/10 | 9/10 | 4/10 | 5/10 | 10/10 | 184.8 |
| Gen3 control | 31/40 | 30/40 | 10/10 | 10/10 | 4/10 | 6/10 | 4/10 | 4/10 | 10/10 | 184.2 |
| Gen3 contrast | 38/40 | 0/40 | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 | 187.0 |

Primary `BOTH positive roads` = both `road` and `road_shift` joint-exact on the same scene. Gen3 control had 9 schema_error outputs; contrast had 2 parse_errors and produced no correct answer of any kind.

Stratification of the primary metric (test manifest only; not used for tuning):
| Adapter | regular (5) | irregular (5) | contrasting (8) | ordinary (2) |
|---|---|---|---|---|
| Gen2 RANDOM | 3/5 | 1/5 | 3/8 | 1/2 |
| Gen3 control | 1/5 | 3/5 | 4/8 | 0/2 |
| Gen3 contrast | 0/5 | 0/5 | 0/8 | 0/2 |

## Frozen independent OSM retest (24 rows, 8 groups; all five generations/adapters, same decode)
| Adapter | valid | joint_exact | base | deadline | road | pair(base,road) | pair(base,deadline) | triplet | infer s |
|---|---|---|---|---|---|---|---|---|---|
| Gen1 | 24/24 | 19/24 | 8/8 | 8/8 | 3/8 | 3/8 | 8/8 | 3/8 | 111.7 |
| Gen2 targeted | 24/24 | 18/24 | 8/8 | 8/8 | 2/8 | 2/8 | 8/8 | 2/8 | 111.4 |
| Gen2 random | 24/24 | 22/24 | 8/8 | 8/8 | 6/8 | 6/8 | 8/8 | 6/8 | 111.8 |
| Gen3 control | 22/24 | 19/24 | 8/8 | 6/8 | 5/8 | 5/8 | 6/8 | 4/8 | 118.3 |
| Gen3 contrast | 24/24 | 0/24 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 115.0 |

Deadline retention on OSM: Gen1/Gen2 8/8 positive + 16/16 negative; contrast 8/8 positive but 0/16 negative; control 6/8 positive + 16/16 negative.

## Blockers / interpretation
- Gen3 contrast collapsed to zero joint-exact on both new synthetic and OSM; it is not a usable adapter. Gen3 control did not improve the primary metric over Gen2 RANDOM (4/10 on both) and regressed on OSM (19/24 vs 22/24; deadline pair 6/8 vs 8/8).
- Gen2 RANDOM remains the best model on this independent OSM retest. No model was tuned or selected on OSM; OSM was run only after synthetic models were frozen.
- Stratification is descriptive: control shifted the 4 correct scene-pairs from regular to irregular, contrast gained none; small denominators (5/5, 8/2) preclude strong claims.
- Training was matched: both arms continued from the same Gen2 RANDOM adapter, fresh optimizer, seed 11, 30 iters, rank 8, batch 1, lr 1e-4, max_seq_length 4096, <=20 GB and <=12 min each; control 254.5 s, contrast 251.6 s, peak ~19.648 GB; adapters 34,913,190 bytes each. Loss is train quality only.

## Chronology / artifacts
- Green light; strict validation 08:29Z; exports 08:29Z; control train 08:29–08:34Z; contrast train 08:34–08:38Z; synthetic inference 08:38–08:47Z; OSM inference 08:49–08:59Z.
- Records: `results/gen3/synthetic_comparison.{json,md}`, `osm_comparison.{json,md}`, `gen3_input_validation.json`, `gen3_log.txt`, `gen3_osm_log.txt`, `progress_gen3_{control,contrast}.jsonl`, per-model `{gen2_random,gen3_control,gen3_contrast}_synthetic_*` and `{gen1,gen2_targeted,gen2_random,gen3_control,gen3_contrast}_osm_*` raw/infer_info/score/details/structured files, adapters under `results/gen3/adapters/`, runner `run_gen3.py`, prep `PREP_PLAN.md`.
- No source/data/queue edits; no OSM overlap by construction; no fourth generation.
